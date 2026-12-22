#!/usr/bin/env python3
"""Independent non-neural Difference Image Analysis (DIA) & Finder-Chart Verifier.

Closes reflection `pipeline_tessreduce_independent_vet`:
Provides a completely independent, physics-only verification path for any
`VETTED_REAL_CANDIDATE` (or known TESS supernova) without relying on AstroLoop
neural scores or SVD CPM (which can over-subtract slow 15-27d SNe):
  1. Static-reference subtraction using:
       a) WCS-aligned alternate-sector quiet reference (`|dSector| >= 3`) when available, AND
       b) In-sector TESSreduce-style 2D background-subtracted quiet-window reference
          (masking out `[t_pk - 4d, t_pk + 12d]` so slow SNe are never erased).
  2. Independent 3x3 PSF-weighted aperture photometry, TESS magnitude calibration
     (`ZP_T = 20.44`), quiet-window SNR, 2D PSF monopole correlation, centroid check,
     and 4-panel astronomical finder-chart PNG output (`runs/dia_reports/<id>_dia.png`).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from snkn.data.cross_sector import build_cross_sector_reference
from snkn.data.cube import CutoutCube, load_cube_npz
from snkn.data.tess_ingest import fetch_tesscut_cube, standardize_cube_30m

TESS_FFI_ZP = 20.44  # Standard TESS FFI photometric zero point (T_mag for 1 e-/s)


def _subtract_2d_sky_plane(flux: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Subtract a robust per-frame 2D linear sky plane fitted to outer border pixels."""
    t_len, h, w = flux.shape
    yy, xx = np.mgrid[0:h, 0:w]
    border = (yy <= 1) | (yy >= h - 2) | (xx <= 1) | (xx >= w - 2)
    yc = (yy - (h - 1) / 2.0)[border]
    xc = (xx - (w - 1) / 2.0)[border]
    A = np.column_stack([np.ones_like(xc), xc, yc])  # (N_b, 3)
    # Full grid design
    Af = np.column_stack([np.ones(h * w), (xx - (w - 1) / 2.0).ravel(), (yy - (h - 1) / 2.0).ravel()])

    clean = np.empty_like(flux, dtype=np.float32)
    sky_med = np.zeros(t_len, dtype=np.float32)
    for t in range(t_len):
        img = flux[t]
        bvals = img[border]
        ok = np.isfinite(bvals)
        if ok.sum() < 12:
            med = float(np.nanmedian(img)) if np.isfinite(img).any() else 0.0
            clean[t] = img - med
            sky_med[t] = med
            continue
        # Clip bright stars in border (> 75th pct)
        p75 = float(np.nanpercentile(bvals[ok], 75))
        keep = ok & (bvals <= p75 + 1e-3)
        if keep.sum() < 8:
            keep = ok
        coef, *_ = np.linalg.lstsq(A[keep], bvals[keep], rcond=None)
        plane = (Af @ coef).reshape(h, w).astype(np.float32)
        clean[t] = img - plane
        sky_med[t] = float(coef[0])
    return clean, sky_med


def _gaussian_psf_kernel(size: int = 5, sigma: float = 0.85) -> np.ndarray:
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    g = np.exp(-0.5 * ((xx - c) ** 2 + (yy - c) ** 2) / (sigma ** 2))
    return (g / g.sum()).astype(np.float32)


def run_independent_dia_verification(
    cube: CutoutCube,
    t_pk: float | None = None,
    dx_px: float = 0.0,
    dy_px: float = 0.0,
    ref_cube: CutoutCube | None = None,
    ref_npz: Path | None = None,
    out_svg: Path | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Run independent non-neural DIA verification on a CutoutCube (+ optional alternate-sector ref)."""
    flux = np.asarray(cube.flux, dtype=np.float32)
    times = np.asarray(cube.time, dtype=np.float64)
    qmask = np.asarray(cube.quality == 0, dtype=bool)
    t_len, h, w = flux.shape
    cy, cx = h // 2, w // 2
    ty = int(np.clip(round(cy + dy_px), 2, h - 3))
    tx = int(np.clip(round(cx + dx_px), 2, w - 3))

    # 1. TESSreduce-style 2D linear sky-plane subtraction per frame
    sky_sub, sky_med = _subtract_2d_sky_plane(flux)
    frame_ok = qmask & np.isfinite(sky_sub[:, ty, tx])
    if frame_ok.sum() < 15:
        frame_ok = np.isfinite(sky_sub[:, ty, tx])

    # Identify peak epoch if not supplied
    if t_pk is None or not np.isfinite(t_pk):
        raw_lc = np.nanmean(sky_sub[:, ty - 1 : ty + 2, tx - 1 : tx + 2], axis=(1, 2))
        ok_idx = np.where(frame_ok)[0]
        if len(ok_idx) > 0:
            k = min(12, max(1, len(ok_idx) // 10))
            sm = np.convolve(np.nan_to_num(raw_lc[ok_idx], nan=0.0), np.ones(k) / k, mode="same")
            t_pk = float(times[ok_idx[int(np.argmax(sm))]])
        else:
            t_pk = float(np.nanmedian(times))

    # 2. Build static quiet reference image:
    used_cross_sector = False
    xref_diag: dict[str, Any] = {}
    if ref_npz is not None and Path(ref_npz).exists():
        d = np.load(ref_npz, allow_pickle=True)
        if "ref_static" in d and d["ref_static"].shape == (h, w):
            ref_static = d["ref_static"].astype(np.float32)
            # Match border sky convention before subtracting aligned static reference
            border = np.ones((h, w), dtype=bool)
            border[2 : h - 2, 2 : w - 2] = False
            b_sky = np.nanmedian(flux[:, border], axis=1)
            raw_x = (flux - b_sky[:, None, None] - ref_static[None, :, :]).astype(np.float32)
            diff_cube, _ = _subtract_2d_sky_plane(raw_x)
            ref_img = ref_static
            xref_diag = {
                "ref_sector": int(d["ref_sector"]),
                "corr_static": round(float(d["corr_static"]), 4),
                "flux_scale": round(float(d["flux_scale"]), 4),
            }
            used_cross_sector = True
    elif ref_cube is not None:
        xref = build_cross_sector_reference(cube, ref_cube)
        if xref is not None:
            xref_diag = {
                "ref_sector": xref.ref_sector,
                "corr_static": xref.corr_static,
                "flux_scale": xref.flux_scale,
                "overlap_frac": xref.overlap_frac,
            }
            diff_cube, _ = _subtract_2d_sky_plane(xref.cross_diff_cube.astype(np.float32))
            ref_img = xref.ref_static_aligned.astype(np.float32)
            used_cross_sector = True

    if not used_cross_sector:
        quiet_mask = frame_ok & ((times < t_pk - 4.0) | (times > t_pk + 12.0))
        if quiet_mask.sum() < max(12, int(0.15 * frame_ok.sum())):
            pix_lc = sky_sub[:, ty, tx]
            p30 = float(np.nanpercentile(pix_lc[frame_ok], 30))
            quiet_mask = frame_ok & (pix_lc <= p30)
        ref_img = np.nanmedian(sky_sub[quiet_mask], axis=0).astype(np.float32)
        diff_cube = (sky_sub - ref_img[None, :, :]).astype(np.float32)
    else:
        quiet_mask = frame_ok & ((times < t_pk - 4.0) | (times > t_pk + 12.0))
        if quiet_mask.sum() < 12:
            quiet_mask = frame_ok

    # 3. Independent 3x3 PSF-weighted aperture photometry + outer 5x5 local annulus correction
    psf3 = _gaussian_psf_kernel(3, sigma=0.85)
    # Effective aperture scaling so total flux of a unit point source is recovered: sum(psf3 * psf3) -> scale
    # For a Gaussian PSF with sigma=0.85, 3x3 encloses ~85% of flux -> divide by sum(psf3^2) * 0.85
    psf3_norm = float(np.sum(psf3 ** 2))
    patch3 = diff_cube[:, ty - 1 : ty + 2, tx - 1 : tx + 2]
    # Local 5x5 outer ring median per frame (removes any residual sub-frame scattered-light gradient)
    y0, y1 = max(0, ty - 2), min(h, ty + 3)
    x0, x1 = max(0, tx - 2), min(w, tx + 3)
    patch5 = diff_cube[:, y0:y1, x0:x1]
    ring_mask = np.ones((y1 - y0, x1 - x0), dtype=bool)
    ry0, rx0 = (ty - 1) - y0, (tx - 1) - x0
    ring_mask[ry0 : ry0 + 3, rx0 : rx0 + 3] = False
    ring_bg = np.nanmedian(patch5[:, ring_mask], axis=1)
    patch3_corr = patch3 - ring_bg[:, None, None]

    # Flux in e-/s (total PSF-recovered flux & central-pixel flux)
    lc_psf_eps = np.nansum(patch3_corr * psf3[None, :, :], axis=(1, 2)) / max(psf3_norm * 0.85, 1e-4)
    lc_pix_eps = patch3_corr[:, 1, 1]

    # Quiet-window baseline & photometric first-difference noise (immune to slow 20d SN wings!)
    q_lc = lc_psf_eps[quiet_mask & np.isfinite(lc_psf_eps)]
    ok_lc = lc_psf_eps[frame_ok & np.isfinite(lc_psf_eps)]
    # First-difference frame-to-frame photometric noise
    if len(ok_lc) >= 10:
        d1 = np.diff(ok_lc)
        sig_diff = float(1.4826 * np.nanmedian(np.abs(d1 - np.nanmedian(d1))) / math.sqrt(2.0))
    else:
        sig_diff = 1.0
    # 6-hour binned noise floor (accounts for residual correlated jitter across ~12 frames)
    if len(q_lc) >= 24:
        n_blk = len(q_lc) // 12
        blk_med = np.array([float(np.nanmedian(q_lc[i * 12 : (i + 1) * 12])) for i in range(n_blk)])
        d_blk = np.diff(blk_med)
        sig_6h = float(1.4826 * np.nanmedian(np.abs(d_blk - np.nanmedian(d_blk))) / math.sqrt(2.0)) if len(d_blk) >= 3 else sig_diff
    else:
        sig_6h = sig_diff
    q_mad = max(sig_6h, sig_diff * 0.5, 0.35)

    # When using a cross-sector quiet reference, baseline is already ~0 (do NOT subtract target-sector median,
    # which would erase a slow supernova bright across the whole sector!).
    # For in-sector ref, use the quiet-window MEDIAN (never a low percentile trough, which turns symmetric ripples into fake peaks!).
    if used_cross_sector:
        q_med = 0.0
        lc_psf_zeroed = lc_psf_eps
    else:
        q_med = float(np.nanmedian(q_lc)) if len(q_lc) else 0.0
        lc_psf_zeroed = lc_psf_eps - q_med
    # Peak window [t_pk - 1.5d, t_pk + 1.5d]
    pk_win = frame_ok & (np.abs(times - t_pk) <= 1.5)
    if pk_win.sum() < 4:
        pk_win = frame_ok & (np.abs(times - t_pk) <= 3.0)
    pk_diff_img = np.nanmedian(diff_cube[pk_win], axis=0).astype(np.float32) if pk_win.sum() > 0 else np.zeros((h, w), dtype=np.float32)
    pk_flux_eps = float(np.nanmedian(lc_psf_zeroed[pk_win])) if pk_win.sum() > 0 else 0.0
    pk_pix_eps = float(np.nanmedian((lc_pix_eps - (0.0 if used_cross_sector else np.nanmedian(lc_pix_eps[quiet_mask])))[pk_win])) if pk_win.sum() > 0 else 0.0
    pk_snr = pk_flux_eps / q_mad
    t_mag = float(TESS_FFI_ZP - 2.5 * math.log10(max(pk_flux_eps, 0.1))) if pk_flux_eps > 0.1 else 25.0

    # Symmetry & cross-sector DC-offset checks (reject symmetric oscillations AND flat cross-sector flux-scale floors!)
    ok_z = lc_psf_zeroed[frame_ok & np.isfinite(lc_psf_zeroed)]
    p05_eps = float(np.nanpercentile(ok_z, 5)) if len(ok_z) >= 12 else 0.0
    neg_depth_eps = float(-p05_eps)
    neg_over_pos = float(neg_depth_eps / max(pk_flux_eps, 1e-4))
    in_sector_rise_eps = float(pk_flux_eps - p05_eps)

    # CCD column-strap correlation check on diff_cube
    col_rows = [r for r in (0, 1, h - 2, h - 1) if abs(r - ty) >= 3]
    if col_rows:
        col_tb = np.nanmean(diff_cube[:, col_rows, tx], axis=1)
        ok_col = frame_ok & np.isfinite(lc_pix_eps) & np.isfinite(col_tb)
        if ok_col.sum() >= 12 and float(np.std(col_tb[ok_col])) > 1e-4 and float(np.std(lc_pix_eps[ok_col])) > 1e-4:
            r_col_strap = float(np.corrcoef(lc_pix_eps[ok_col], col_tb[ok_col])[0, 1])
            if not np.isfinite(r_col_strap):
                r_col_strap = 0.0
        else:
            r_col_strap = 0.0
    else:
        r_col_strap = 0.0

    # Outer comparison-star correlation check (reject global camera thermal-focus breathing!)
    outer_mask = np.ones((h, w), dtype=bool)
    outer_mask[max(0, ty - 3) : min(h, ty + 4), max(0, tx - 3) : min(w, tx + 4)] = False
    ref_out = np.where(outer_mask, ref_img, -np.inf)
    # Top 8 brightest outer star pixels
    flat_idx = np.argsort(ref_out.ravel())[-8:]
    oy, ox = np.unravel_index(flat_idx, (h, w))
    comp_lc = np.nanmean(diff_cube[:, oy, ox], axis=1)
    ok_c = frame_ok & np.isfinite(lc_psf_zeroed) & np.isfinite(comp_lc)
    if ok_c.sum() >= 12 and float(np.std(comp_lc[ok_c])) > 1e-4 and float(np.std(lc_psf_zeroed[ok_c])) > 1e-4:
        r_comp = float(np.corrcoef(lc_psf_zeroed[ok_c], comp_lc[ok_c])[0, 1])
        if not np.isfinite(r_comp):
            r_comp = 0.0
    else:
        r_comp = 0.0

    # 4. 2D PSF monopole check on 5x5 peak difference stamp (compute BOTH active ref AND same-camera in-sector quiet diff!)
    psf5 = _gaussian_psf_kernel(5, sigma=0.90)
    def _psf_metrics(dimg: np.ndarray) -> tuple[float, float, float]:
        st5 = dimg[y0:y1, x0:x1].copy()
        if st5.shape != (5, 5) or not np.isfinite(st5).all():
            return 0.0, 99.0, 0.0
        st5_z = st5 - float(np.median(st5[ring_mask]))
        a = st5_z.ravel() - float(np.mean(st5_z))
        b = psf5.ravel() - float(np.mean(psf5))
        r_p = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
        c3 = np.clip(st5_z[1:4, 1:4], 0.0, None)
        s3 = float(c3.sum())
        if s3 > 1e-4:
            gy, gx = np.mgrid[-1:2, -1:2]
            cdx = float((c3 * gx).sum() / s3)
            cdy = float((c3 * gy).sum() / s3)
        else:
            cdx, cdy = 0.0, 0.0
        cent = float(math.hypot(cdx, cdy) * 21.0)
        rstd = float(np.std(st5_z[ring_mask])) + 1e-4
        conc = float(st5_z[2, 2] / rstd)
        return r_p, cent, conc

    psf_corr, cent_off_arcsec, peak_conc = _psf_metrics(pk_diff_img)
    # Same-camera in-sector (peak - lowest-25%-quiet) eliminates cross-sector camera-rotation PSF mismatch!
    pix_lc_raw = sky_sub[:, ty, tx]
    p25_in = float(np.nanpercentile(pix_lc_raw[frame_ok], 25)) if frame_ok.sum() >= 12 else 0.0
    in_q = frame_ok & (pix_lc_raw <= p25_in)
    if in_q.sum() >= 6 and pk_win.sum() >= 4:
        in_diff_img = (np.nanmedian(sky_sub[pk_win], axis=0) - np.nanmedian(sky_sub[in_q], axis=0)).astype(np.float32)
        in_r, in_cent, in_conc = _psf_metrics(in_diff_img)
        if in_r > psf_corr:
            psf_corr, cent_off_arcsec, peak_conc = in_r, in_cent, in_conc
            pk_diff_img = in_diff_img
            # Also recover same-camera flux if cross-sector had negative host-scale mismatch
            if pk_flux_eps < 2.0:
                in_p3 = in_diff_img[ty - 1 : ty + 2, tx - 1 : tx + 2] - float(np.median(in_diff_img[y0:y1, x0:x1][ring_mask]))
                in_flx = float(np.nansum(in_p3 * psf3) / max(psf3_norm * 0.85, 1e-4))
                if in_flx > pk_flux_eps:
                    pk_flux_eps = in_flx
                    pk_snr = pk_flux_eps / q_mad
                    t_mag = float(TESS_FFI_ZP - 2.5 * math.log10(max(pk_flux_eps, 0.1))) if pk_flux_eps > 0.1 else 25.0

    # 5. Sky correlation check (earthshine guard)
    ok_both = frame_ok & np.isfinite(lc_psf_zeroed) & np.isfinite(sky_med)
    if ok_both.sum() >= 10:
        r_sky = float(np.corrcoef(lc_psf_zeroed[ok_both], sky_med[ok_both])[0, 1])
        if not np.isfinite(r_sky):
            r_sky = 0.0
    else:
        r_sky = 0.0

    # 5b. 2D-axis PSF wing check (kills 1-pixel and 2-pixel vertical cosmic-ray RTS hot-pixel steps!)
    # A real TESS optical PSF (sigma~0.85 px) deposits flux along BOTH horizontal and vertical axes (>=14% of peak);
    # a single-pixel or 2-pixel vertical cosmic-ray hot-pixel jump has ~0% flux in horizontal neighbors!
    p5_chk = pk_diff_img[max(0, ty - 2) : min(h, ty + 3), max(0, tx - 2) : min(w, tx + 3)]
    ring_bg = float(np.nanmedian(pk_diff_img[y0:y1, x0:x1][ring_mask])) if np.any(ring_mask) else 0.0
    if p5_chk.shape == (5, 5):
        p5_sub = np.nan_to_num(p5_chk - ring_bg, nan=0.0)
        # Anchor on brightest pixel in central 3x3
        iy_p, ix_p = np.unravel_index(int(np.argmax(p5_sub[1:4, 1:4])), (3, 3))
        cy_p, cx_p = 1 + iy_p, 1 + ix_p
        pk_c = float(p5_sub[cy_p, cx_p])
        if pk_c > 0.5:
            horiz_r = 0.5 * (float(p5_sub[cy_p, cx_p - 1]) + float(p5_sub[cy_p, cx_p + 1])) / pk_c
            vert_r = 0.5 * (float(p5_sub[cy_p - 1, cx_p]) + float(p5_sub[cy_p + 1, cx_p])) / pk_c
            axis_min_ratio = float(min(horiz_r, vert_r))
        else:
            axis_min_ratio = 0.0
    else:
        axis_min_ratio = 0.5

    # 6. Physical DIA Verdict
    flags = []
    if pk_flux_eps < 2.0:
        flags.append(f"weak_dia_flux({pk_flux_eps:.2f}e-/s)")
    if pk_snr < 4.5:
        flags.append(f"low_dia_snr({pk_snr:.2f})")
    if psf_corr < 0.45:
        flags.append(f"poor_dia_psf(r={psf_corr:.2f})")
    if axis_min_ratio < 0.14:
        flags.append(f"cosmic_ray_rts_hot_pixel(axis_min={axis_min_ratio:.2f})")
    if (abs(r_sky) > 0.65 and pk_flux_eps < 20.0) or abs(r_sky) > 0.85:
        flags.append(f"sky_correlated(r_sky={r_sky:.2f})")
    if r_comp >= 0.72:
        flags.append(f"compstar_thermal_breathing(r_comp={r_comp:.2f})")
    if neg_over_pos >= 0.72 and neg_depth_eps >= 3.0 * q_mad:
        flags.append(f"symmetric_ripple(neg/pos={neg_over_pos:.2f})")
    if used_cross_sector and p05_eps > 0.50 * pk_flux_eps and in_sector_rise_eps < max(5.0, 0.25 * pk_flux_eps):
        flags.append(f"cross_sector_dc_offset_mismatch(p05={p05_eps:.1f},pk={pk_flux_eps:.1f},rise={in_sector_rise_eps:.1f})")
    if abs(r_col_strap) >= 0.72 and pk_pix_eps < 15.0:
        flags.append(f"ccd_column_strap(r_col={r_col_strap:.2f})")

    if not flags:
        dia_verdict = "DIA_CONFIRMED"
    elif (
        pk_snr >= 3.5
        and psf_corr >= 0.35
        and axis_min_ratio >= 0.14
        and abs(r_sky) <= 0.85
        and pk_flux_eps >= 1.2
        and r_comp < 0.72
        and neg_over_pos < 0.72
        and abs(r_col_strap) < 0.72
        and not (used_cross_sector and p05_eps > 0.50 * pk_flux_eps and in_sector_rise_eps < max(5.0, 0.25 * pk_flux_eps))
    ):
        dia_verdict = "DIA_MARGINAL"
    else:
        dia_verdict = "DIA_REJECTED"

    res: dict[str, Any] = {
        "cube_id": label or cube.cube_id,
        "sector": int(cube.sector),
        "ra": round(float(cube.ra), 5),
        "dec": round(float(cube.dec), 5),
        "t_pk_btjd": round(float(t_pk), 3),
        "used_cross_sector_ref": bool(used_cross_sector),
        "cross_sector_diag": xref_diag,
        "peak_flux_eps": round(pk_flux_eps, 2),
        "peak_pix_eps": round(pk_pix_eps, 2),
        "quiet_mad_eps": round(q_mad, 3),
        "peak_snr": round(pk_snr, 2),
        "tess_mag_est": round(t_mag, 2),
        "psf_corr_5x5": round(psf_corr, 3),
        "peak_concentration": round(peak_conc, 2),
        "centroid_offset_arcsec": round(cent_off_arcsec, 1),
        "r_sky": round(r_sky, 3),
        "r_comp": round(r_comp, 3),
        "r_col_strap": round(r_col_strap, 3),
        "neg_over_pos": round(neg_over_pos, 3),
        "dia_verdict": dia_verdict,
        "flags": flags,
        "svg_path": str(out_svg) if out_svg is not None else None,
    }

    # 7. Render 4-panel publication-grade SVG finder chart if requested (zero external deps!)
    if out_svg is not None:
        out_svg.parent.mkdir(parents=True, exist_ok=True)
        _render_finder_svg(
            out_svg=out_svg,
            times=times,
            frame_ok=frame_ok,
            lc_psf=lc_psf_zeroed,
            t_pk=t_pk,
            q_mad=q_mad,
            ref_img=ref_img,
            pk_diff_img=pk_diff_img,
            tx=tx,
            ty=ty,
            cx=cx,
            cy=cy,
            res=res,
        )

    return res


def _lerp_rgb(stops: list[tuple[float, tuple[int, int, int]]], v: float) -> str:
    v = max(0.0, min(1.0, float(v)))
    for i in range(len(stops) - 1):
        t0, c0 = stops[i]
        t1, c1 = stops[i + 1]
        if v <= t1:
            f = (v - t0) / max(t1 - t0, 1e-9)
            r = int(round(c0[0] + f * (c1[0] - c0[0])))
            g = int(round(c0[1] + f * (c1[1] - c0[1])))
            b = int(round(c0[2] + f * (c1[2] - c0[2])))
            return f"rgb({r},{g},{b})"
    c = stops[-1][1]
    return f"rgb({c[0]},{c[1]},{c[2]})"


_VIRIDIS = [(0.0, (68, 1, 84)), (0.25, (59, 82, 139)), (0.5, (33, 145, 140)), (0.75, (94, 201, 98)), (1.0, (253, 231, 37))]
_RDBU_R = [(0.0, (37, 99, 235)), (0.25, (147, 197, 253)), (0.5, (15, 23, 42)), (0.75, (251, 146, 60)), (1.0, (244, 63, 94))]


def _render_finder_svg(
    *,
    out_svg: Path,
    times: np.ndarray,
    frame_ok: np.ndarray,
    lc_psf: np.ndarray,
    t_pk: float,
    q_mad: float,
    ref_img: np.ndarray,
    pk_diff_img: np.ndarray,
    tx: int,
    ty: int,
    cx: int,
    cy: int,
    res: dict[str, Any],
) -> None:
    W, H = 980, 620
    t_ok = times[frame_ok]
    t0 = float(np.nanmin(t_ok)) if len(t_ok) else 0.0
    t_rel = t_ok - t0
    y_ok = lc_psf[frame_ok]
    t_pk_rel = t_pk - t0
    tmax = max(float(np.nanmax(t_rel)) if len(t_rel) else 27.0, 1.0)

    # 3-hr median bins for crisp light curve
    nb = max(24, int(tmax / 0.125))
    edges = np.linspace(0.0, tmax, nb + 1)
    bx, by = [], []
    for i in range(nb):
        m = (t_rel >= edges[i]) & (t_rel < edges[i + 1]) & np.isfinite(y_ok)
        if m.sum() >= 2:
            bx.append(0.5 * (edges[i] + edges[i + 1]))
            by.append(float(np.nanmedian(y_ok[m])))

    ymin = min(float(np.nanpercentile(by, 2)) if by else -5.0, -3.5 * q_mad)
    ymax = max(float(np.nanpercentile(by, 99)) if by else 10.0, 5.0 * q_mad, res["peak_flux_eps"] * 1.15)
    if ymax - ymin < 1.0:
        ymax = ymin + 5.0

    # Light-curve box
    lx, ly, lw, lh = 65, 58, 885, 220

    def _px(t: float) -> float:
        return lx + (t / tmax) * lw

    def _py(y: float) -> float:
        return ly + lh - ((y - ymin) / (ymax - ymin)) * lh

    v_col = "#34d399" if res["dia_verdict"] == "DIA_CONFIRMED" else ("#fbbf24" if res["dia_verdict"] == "DIA_MARGINAL" else "#f87171")
    ref_tag = f"Cross-Sector Ref S{res['cross_sector_diag'].get('ref_sector', '?')}" if res["used_cross_sector_ref"] else "In-Sector Quiet Ref"

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0b101b;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;">',
        f'<text x="24" y="32" fill="{v_col}" font-size="15" font-weight="bold">Independent Physics DIA Verification — {res["cube_id"]} (S{res["sector"]}) · {ref_tag} · [{res["dia_verdict"]}]</text>',
        f'<rect x="{lx}" y="{ly}" width="{lw}" height="{lh}" fill="#111827" stroke="#2c3a57" rx="6"/>',
        # Peak window highlight
        f'<rect x="{max(lx, _px(t_pk_rel - 1.5)):.1f}" y="{ly}" width="{min(lw, _px(t_pk_rel + 1.5) - max(lx, _px(t_pk_rel - 1.5))):.1f}" height="{lh}" fill="#f43f5e" fill-opacity="0.14"/>',
        f'<line x1="{lx}" y1="{_py(0.0):.1f}" x2="{lx+lw}" y2="{_py(0.0):.1f}" stroke="#475569" stroke-dasharray="4,4"/>',
        f'<line x1="{lx}" y1="{_py(3.0*q_mad):.1f}" x2="{lx+lw}" y2="{_py(3.0*q_mad):.1f}" stroke="#f59e0b" stroke-dasharray="3,3" stroke-opacity="0.7"/>',
        f'<line x1="{_px(t_pk_rel):.1f}" y1="{ly}" x2="{_px(t_pk_rel):.1f}" y2="{ly+lh}" stroke="#fb7185" stroke-dasharray="5,3"/>',
    ]

    # Polyline for 3h DIA flux
    if bx:
        pts = " ".join(f"{_px(x):.1f},{_py(y):.1f}" for x, y in zip(bx, by))
        parts.append(f'<polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{pts}"/>')
    parts.append(f'<text x="{lx+8}" y="{ly+16}" fill="#94a3b8" font-size="11">3h Median PSF-Recovered Flux (e-/s) · Peak={res["peak_flux_eps"]:.2f} e-/s ({res["peak_snr"]:.1f}σ) · T_mag≈{res["tess_mag_est"]:.2f}</text>')
    parts.append(f'<text x="{lx+lw-150}" y="{ly+lh-8}" fill="#94a3b8" font-size="10">0 → {tmax:.1f} days (BTJD)</text>')

    # Helper to draw 17x17 heatmap panel
    def _draw_img(img: np.ndarray, ox: int, oy: int, side: int, stops, sym: bool, title: str, ring_col: str) -> None:
        ih, iw = img.shape
        cell = side / float(iw)
        parts.append(f'<text x="{ox}" y="{oy-8}" fill="#cbd5e1" font-size="12" font-weight="bold">{title}</text>')
        arr = np.nan_to_num(img, nan=0.0)
        if sym:
            vlim = max(float(np.percentile(np.abs(arr), 99)), 2.0)
            norm = (arr + vlim) / (2.0 * vlim)
        else:
            sc = max(float(np.percentile(np.abs(arr), 75)), 5.0)
            a2 = np.arcsinh(arr / sc)
            lo, hi = float(np.percentile(a2, 2)), float(np.percentile(a2, 99))
            norm = (a2 - lo) / max(hi - lo, 1e-6)
        for r in range(ih):
            for c in range(iw):
                # origin=lower -> flip y
                ry = oy + (ih - 1 - r) * cell
                rx = ox + c * cell
                col = _lerp_rgb(stops, float(norm[r, c]))
                parts.append(f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{cell+0.4:.1f}" height="{cell+0.4:.1f}" fill="{col}"/>')
        # Transient circle
        tcx = ox + (tx + 0.5) * cell
        tcy = oy + (ih - 1 - ty + 0.5) * cell
        parts.append(f'<circle cx="{tcx:.1f}" cy="{tcy:.1f}" r="{cell*1.15:.1f}" fill="none" stroke="{ring_col}" stroke-width="2.2"/>')
        parts.append(f'<rect x="{ox}" y="{oy}" width="{side}" height="{side}" fill="none" stroke="#334155"/>')

    _draw_img(ref_img, 65, 326, 255, _VIRIDIS, False, "Static Quiet Reference (arcsinh)", "#fb7185")
    _draw_img(pk_diff_img, 365, 326, 255, _RDBU_R, True, f"Peak Difference Image (r_psf={res['psf_corr_5x5']:.2f})", "#facc15")

    # Right telemetry card
    tx0, ty0 = 660, 326
    parts.append(f'<rect x="{tx0}" y="{ty0}" width="290" height="255" fill="#0f172a" stroke="{v_col}" stroke-width="1.6" rx="8"/>')
    lines = [
        (f"VERDICT:   {res['dia_verdict']}", v_col, "bold"),
        (f"Target:    {res['cube_id']} (S{res['sector']})", "#e2e8f0", "normal"),
        (f"Sky (deg): {res['ra']:.4f}, {res['dec']:.4f}", "#cbd5e1", "normal"),
        (f"Peak BTJD: {res['t_pk_btjd']:.3f}", "#cbd5e1", "normal"),
        (f"Ref Mode:  {ref_tag}", "#38bdf8", "normal"),
        ("────────────────────────────", "#334155", "normal"),
        (f"Peak Flux: {res['peak_flux_eps']:.2f} e-/s (px {res['peak_pix_eps']:.2f})", "#f8fafc", "bold"),
        (f"Est T_mag: {res['tess_mag_est']:.2f} mag (ZP=20.44)", "#facc15", "bold"),
        (f"Quiet MAD: {res['quiet_mad_eps']:.3f} e-/s", "#cbd5e1", "normal"),
        (f"Peak SNR:  {res['peak_snr']:.2f} σ", "#34d399" if res["peak_snr"] >= 5 else "#fbbf24", "bold"),
        (f"5x5 r_psf: {res['psf_corr_5x5']:.3f} (conc {res['peak_concentration']:.1f}σ)", "#cbd5e1", "normal"),
        (f"Centroid:  {res['centroid_offset_arcsec']:.1f}\" offset", "#cbd5e1", "normal"),
        (f"Sky Corr:  r_sky = {res['r_sky']:+.3f}", "#cbd5e1", "normal"),
        (f"Flags:     {', '.join(res['flags']) if res['flags'] else 'CLEAN'}", "#94a3b8", "normal"),
    ]
    for i, (txt, col, wt) in enumerate(lines):
        parts.append(f'<text x="{tx0+14}" y="{ty0+22 + i*16.5:.1f}" fill="{col}" font-size="11" font-weight="{wt}">{txt}</text>')

    parts.append("</svg>")
    out_svg.write_text("\n".join(parts))


def main() -> None:
    ap = argparse.ArgumentParser(description="Independent Physics DIA & Finder-Chart Verifier")
    ap.add_argument("--cube", type=Path, default=None, help="Path to local .npz CutoutCube")
    ap.add_argument("--ref-cube", type=Path, default=None, help="Optional alternate-sector .npz CutoutCube")
    ap.add_argument("--ref-npz", type=Path, default=None, help="Optional pre-aligned crossref .npz")
    ap.add_argument("--ra", type=float, default=None, help="Sky RA (deg) if fetching via TESScut")
    ap.add_argument("--dec", type=float, default=None, help="Sky Dec (deg) if fetching via TESScut")
    ap.add_argument("--sector", type=int, default=None, help="TESS sector if fetching via TESScut")
    ap.add_argument("--ref-sector", type=int, default=None, help="Optional alternate quiet TESS sector")
    ap.add_argument("--t-pk", type=float, default=None, help="Optional peak BTJD")
    ap.add_argument("--dx", type=float, default=0.0, help="Transient X pixel offset from center")
    ap.add_argument("--dy", type=float, default=0.0, help="Transient Y pixel offset from center")
    ap.add_argument("--label", type=str, default=None, help="Label for output report")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs" / "dia_reports")
    args = ap.parse_args()

    if args.cube is not None:
        cube = load_cube_npz(args.cube)
        ref = load_cube_npz(args.ref_cube) if args.ref_cube is not None else None
    elif args.ra is not None and args.dec is not None and args.sector is not None:
        raw = fetch_tesscut_cube(args.ra, args.dec, sector=args.sector, cube_id=args.label or f"DIA_S{args.sector}", size=17)
        if raw is None:
            raise SystemExit("Failed to fetch target cube from TESScut")
        cube = standardize_cube_30m(raw)
        ref = None
        if args.ref_sector is not None:
            rraw = fetch_tesscut_cube(args.ra, args.dec, sector=args.ref_sector, cube_id=f"REF_S{args.ref_sector}", size=17)
            if rraw is not None:
                ref = standardize_cube_30m(rraw)
    else:
        raise SystemExit("Provide either --cube or (--ra --dec --sector)")

    lbl = args.label or cube.cube_id
    out_svg = args.out_dir / f"{lbl}_dia.svg"
    res = run_independent_dia_verification(
        cube, t_pk=args.t_pk, dx_px=args.dx, dy_px=args.dy, ref_cube=ref, ref_npz=args.ref_npz, out_svg=out_svg, label=lbl
    )
    out_json = args.out_dir / f"{lbl}_dia.json"
    out_json.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
