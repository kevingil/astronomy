"""AstroLoop v0.7.0: Cross-Sector WCS Static Reference Subtraction & Multi-Sector Persistence.

Eliminates within-sector slow-SN self-subtraction and instantly flags persistent variable stars
by aligning a quiet prior/alternate TESS sector onto the target sector's exact pixel grid via
sub-pixel FITS WCS affine mapping + photometric flux scaling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import affine_transform

from .cube import CutoutCube


@dataclass
class CrossSectorReference:
    """Aligned static reference image & multi-sector variability diagnostics on target pixel grid."""

    ref_sector: int
    ref_static_aligned: np.ndarray  # (H, W) float32 reference median aligned & flux-scaled to target
    ref_rms_aligned: np.ndarray  # (H, W) float32 reference per-pixel robust RMS (persistent variable map!)
    cross_diff_cube: np.ndarray  # (T, H, W) float32 (target_sky_sub - ref_static_aligned)
    flux_scale: float
    flux_offset: float
    corr_static: float  # Pearson correlation between target & aligned reference static images
    overlap_frac: float


def _fit_wcs_affine_map(wcs_tgt: WCS, wcs_ref: WCS, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray] | None:
    """Compute exact 2D affine mapping (y_ref, x_ref) = A @ (y_tgt, x_tgt) + b from FITS WCS."""
    H, W = shape
    ys, xs = np.mgrid[1 : H - 1 : 2, 1 : W - 1 : 2]
    yt = ys.ravel().astype(np.float64)
    xt = xs.ravel().astype(np.float64)
    try:
        sky = wcs_tgt.pixel_to_world(xt, yt)
        xr, yr = wcs_ref.world_to_pixel(sky)
        xr = np.asarray(xr, dtype=np.float64)
        yr = np.asarray(yr, dtype=np.float64)
    except Exception:
        return None
    ok = np.isfinite(xr) & np.isfinite(yr)
    if np.sum(ok) < 6:
        return None
    M = np.column_stack([yt[ok], xt[ok], np.ones(np.sum(ok), dtype=np.float64)])
    cy, *_ = np.linalg.lstsq(M, yr[ok], rcond=None)
    cx, *_ = np.linalg.lstsq(M, xr[ok], rcond=None)
    A = np.array([[cy[0], cy[1]], [cx[0], cx[1]]], dtype=np.float64)
    b = np.array([cy[2], cx[2]], dtype=np.float64)
    if not (np.isfinite(A).all() and np.isfinite(b).all()):
        return None
    return A, b


def build_cross_sector_reference(
    target_cube: CutoutCube,
    ref_cube: CutoutCube,
) -> CrossSectorReference | None:
    """Align `ref_cube` onto `target_cube` pixel grid and compute static-reference difference cube.

    Works completely locally on any two CutoutCubes with FITS `wcs_hdr` metadata (zero network calls).
    Returns None if WCS headers are missing or aligned static images fail quality correlation check.
    """
    t_hdr = target_cube.meta.get("wcs_hdr") if isinstance(target_cube.meta, dict) else None
    r_hdr = ref_cube.meta.get("wcs_hdr") if isinstance(ref_cube.meta, dict) else None
    if not t_hdr or not r_hdr:
        return None
    try:
        wcs_t = WCS(fits.Header.fromstring(t_hdr, sep="\n"))
        wcs_r = WCS(fits.Header.fromstring(r_hdr, sep="\n"))
    except Exception:
        return None

    # Build sky-subtracted target & reference flux stacks
    def _sky_sub(cube: CutoutCube) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ok = (cube.quality == 0) & np.isfinite(cube.time)
        fl = cube.flux[ok].astype(np.float64) if np.sum(ok) >= 10 else cube.flux.astype(np.float64)
        H, W = fl.shape[1], fl.shape[2]
        border = np.ones((H, W), dtype=bool)
        border[2 : H - 2, 2 : W - 2] = False
        sky = np.nanmedian(fl[:, border], axis=1)
        sub = fl - sky[:, None, None]
        med = np.nanmedian(sub, axis=0)
        mad = np.nanmedian(np.abs(sub - med[None, :, :]), axis=0) * 1.4826
        return sub, med, mad

    tgt_sub, tgt_med, _ = _sky_sub(target_cube)
    _, ref_med, ref_rms = _sky_sub(ref_cube)
    H, W = tgt_med.shape

    ab = _fit_wcs_affine_map(wcs_t, wcs_r, (H, W))
    if ab is None:
        return None
    A, b = ab

    # Reproject reference static image, RMS map, and valid mask onto target pixel grid
    ref_med_clean = np.where(np.isfinite(ref_med), ref_med, 0.0)
    ref_rms_clean = np.where(np.isfinite(ref_rms), ref_rms, 0.0)
    valid_r = np.isfinite(ref_med).astype(np.float64)

    ref_al = affine_transform(ref_med_clean, A, offset=b, output_shape=(H, W), order=3, mode="constant", cval=np.nan)
    rms_al = affine_transform(ref_rms_clean, A, offset=b, output_shape=(H, W), order=1, mode="constant", cval=np.nan)
    val_al = affine_transform(valid_r, A, offset=b, output_shape=(H, W), order=1, mode="constant", cval=0.0)

    ok_pix = (val_al > 0.95) & np.isfinite(ref_al) & np.isfinite(tgt_med)
    overlap_frac = float(np.mean(ok_pix))
    if overlap_frac < 0.65 or np.sum(ok_pix) < 40:
        return None

    # Robust linear flux scale + offset fit on outer quiet pixels (excluding 5x5 core so a bright SN won't bias scale!)
    yy, xx = np.mgrid[0:H, 0:W]
    tx, ty = float(target_cube.target_xy[0]), float(target_cube.target_xy[1])
    fit_m = ok_pix & (np.hypot(xx - tx, yy - ty) >= 2.5)
    if np.sum(fit_m) < 20:
        fit_m = ok_pix

    x_v = ref_al[fit_m]
    y_v = tgt_med[fit_m]
    # Trimmed least-squares (drop top/bottom 10% residuals to resist stars/transients)
    M = np.column_stack([x_v, np.ones_like(x_v)])
    coef, *_ = np.linalg.lstsq(M, y_v, rcond=None)
    resid = np.abs(y_v - (coef[0] * x_v + coef[1]))
    keep = resid <= np.percentile(resid, 85)
    if np.sum(keep) >= 12:
        coef, *_ = np.linalg.lstsq(M[keep], y_v[keep], rcond=None)
    scale = float(np.clip(coef[0], 0.3, 3.0))
    offset = float(coef[1])

    ref_scaled = (scale * ref_al + offset).astype(np.float32)
    rms_scaled = (scale * np.maximum(rms_al, 0.0)).astype(np.float32)

    # Pearson correlation between static target and scaled reference
    a0 = tgt_med[ok_pix] - np.mean(tgt_med[ok_pix])
    b0 = ref_scaled[ok_pix] - np.mean(ref_scaled[ok_pix])
    corr = float(np.dot(a0, b0) / (np.linalg.norm(a0) * np.linalg.norm(b0) + 1e-9))
    if not np.isfinite(corr) or corr < 0.70:
        return None

    # Full-time target sky-subtracted flux minus aligned quiet prior-sector static frame!
    fl_all = target_cube.flux.astype(np.float64)
    border = np.ones((H, W), dtype=bool)
    border[2 : H - 2, 2 : W - 2] = False
    sky_all = np.nanmedian(fl_all[:, border], axis=1)
    cross_diff = (fl_all - sky_all[:, None, None] - ref_scaled[None, :, :]).astype(np.float32)

    return CrossSectorReference(
        ref_sector=int(ref_cube.sector),
        ref_static_aligned=ref_scaled,
        ref_rms_aligned=rms_scaled,
        cross_diff_cube=cross_diff,
        flux_scale=round(scale, 4),
        flux_offset=round(offset, 2),
        corr_static=round(corr, 4),
        overlap_frac=round(overlap_frac, 3),
    )


def check_multi_sector_persistence(
    ref_cube: CutoutCube,
    ra_tr: float,
    dec_tr: float,
    peak_flux_target_eps: float,
) -> dict[str, Any]:
    """Check if the exact transient sky coordinate (ra_tr, dec_tr) also flared in a different TESS sector."""
    r_hdr = ref_cube.meta.get("wcs_hdr") if isinstance(ref_cube.meta, dict) else None
    if not r_hdr:
        return {"available": False}
    try:
        from astropy.coordinates import SkyCoord

        wcs_r = WCS(fits.Header.fromstring(r_hdr, sep="\n"))
        xr, yr = wcs_r.world_to_pixel(SkyCoord(ra_tr, dec_tr, unit="deg"))
        ix, iy = int(round(float(xr))), int(round(float(yr)))
    except Exception:
        return {"available": False}

    T, H, W = ref_cube.flux.shape
    if not (2 <= ix < W - 2 and 2 <= iy < H - 2):
        return {"available": False}

    ok = (ref_cube.quality == 0) & np.isfinite(ref_cube.time)
    if np.sum(ok) < 20:
        return {"available": False}
    fl = ref_cube.flux[ok].astype(np.float64)
    border = np.ones((H, W), dtype=bool)
    border[2 : H - 2, 2 : W - 2] = False
    sky = np.nanmedian(fl[:, border], axis=1)
    pix = fl[:, iy, ix] - sky
    med = float(np.nanmedian(pix))
    mad = float(np.nanmedian(np.abs(pix - med))) * 1.4826 + 1e-4
    # First-difference photometric noise
    dd = np.diff(pix)
    sig_diff = float(np.nanmedian(np.abs(dd - np.nanmedian(dd))) * 1.4826 / np.sqrt(2.0)) + 1e-4
    p98 = float(np.nanpercentile(pix, 98))
    p02 = float(np.nanpercentile(pix, 2))
    exc_eps = p98 - med
    exc_snr = exc_eps / sig_diff
    mad_ratio = mad / sig_diff

    # v0.7.2 Strap / bright-neighbor wing guard:
    # Distinguish a genuine isolated variable star centered at (ix, iy) from a repeating CCD column strap
    # (empty sky med <= 15 e-/s or |r_col_strap| >= 0.65) or an unrelated bright neighbor star 2-3 px away!
    fsub = fl - sky[:, None, None]
    col_rows = [r for r in (0, 1, H - 2, H - 1) if abs(r - iy) >= 3]
    if col_rows:
        col_tb = np.nanmean(fsub[:, col_rows, ix], axis=1)
        col_tb = col_tb - np.nanmedian(col_tb)
        pix_c = pix - med
        m_c = np.isfinite(pix_c) & np.isfinite(col_tb)
        r_col = float(np.corrcoef(pix_c[m_c], col_tb[m_c])[0, 1]) if m_c.sum() > 15 and np.std(col_tb[m_c]) > 1e-6 and np.std(pix_c[m_c]) > 1e-6 else 0.0
        if not np.isfinite(r_col):
            r_col = 0.0
    else:
        r_col = 0.0

    y0_b, y1_b = max(0, iy - 3), min(H, iy + 4)
    x0_b, x1_b = max(0, ix - 3), min(W, ix + 4)
    std_box = np.nanstd(fsub[:, y0_b:y1_b, x0_b:x1_b], axis=0)
    by, bx = np.unravel_index(int(np.nanargmax(std_box)), std_box.shape)
    var_pk_dist = float(np.hypot((x0_b + bx) - ix, (y0_b + by) - iy))
    is_strap_or_wing = bool(abs(r_col) >= 0.65 or med <= 15.0 or var_pk_dist > 1.8)

    # Persistent variable / repeating ramp if ref sector shows >= 35% of target's peak at >= 6.5σ,
    # OR strong multi-sector repeating variability/ramp (>= 10σ AND mad/sig >= 4.0, catches C076-style 26σ bright-wing ramps!)
    is_persistent = bool(
        (exc_snr >= 6.5 and exc_eps >= 0.35 * max(peak_flux_target_eps, 1.0))
        or (mad_ratio >= 3.2 and (p98 - p02) >= 0.50 * max(peak_flux_target_eps, 1.0))
        or (exc_snr >= 10.0 and mad_ratio >= 4.0)
    )
    return {
        "available": True,
        "ref_sector": int(ref_cube.sector),
        "ref_px": [ix, iy],
        "ref_static_eps": round(med, 1),
        "ref_exc_eps": round(exc_eps, 2),
        "ref_exc_snr": round(exc_snr, 2),
        "ref_mad_over_sigdiff": round(mad_ratio, 2),
        "ref_r_col_strap": round(r_col, 3),
        "ref_var_pk_dist_px": round(var_pk_dist, 2),
        "is_strap_or_wing": is_strap_or_wing,
        "is_persistent_variable": is_persistent,
    }
