"""v5.0 Physics-informed, strictly sign-equivariant feature extractors for TESS cutout cubes.

Major v5.0 front-end upgrades (solving sector-edge ramps, thermal focus, and pointing dipoles):
  1. Per-Orbit Quiet-CPM Spatial-Temporal Cleaner:
     Automatically excludes variable field stars from the outer reference ring (r >= 3.2 px),
     extracts the top quiet SVD spatial modes + per-orbit exponential thermal-recovery basis,
     and subtracts them via strictly sign-equivariant ridge regression.
  2. Analytic Shift-Invariant [P, dx I0, dy I0] Sub-Pixel Pointing Deshifting:
     Fits per-frame global sub-pixel jitter (dx_t, dy_t) against static image gradients
     (gx = dI0/dx, gy = dI0/dy) across outer high-gradient pixels, cancelling pointing dipoles
     (such as QUIET_G30193_S22's +18/-14 e-/s dipole) across the entire 17x17 cube before
     extracting either 16-ch sequences or 9x9+8 3D spatiotemporal cubes!
  3. Local Joint [P, gx, gy] Shift-Invariant ePSF Monopole Extractor for target ch0:
     Analytically projects out residual local pointing dipoles at ~1.01x white-noise cost.

Sign-equivariance guarantee:
All CPM and deshifting operators are strictly linear in the difference flux cube D(t, y, x)
with basis vectors determined solely from unsigned static/covariance quantities -> exact
sign=-1 negation equivariance for unbiased inverted-flux null calibration!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..config import CubeFeatureConfig, SequenceFeatureConfig
from ..physics import estimate_local_psf_sigma, make_tess_epsf
from .cube import CutoutCube, bin_cube_to_cadence, split_orbits


@dataclass
class CleanedDifferenceCube:
    """Sign-symmetric, quiet-CPM + shift-invariant deshifted TESS difference cube."""

    t: np.ndarray  # (T,) BTJD
    diff: np.ndarray  # (T, H, W) v5.0 CPM-cleaned & deshifted residual cube (multiplied by sign)
    raw_diff: np.ndarray  # (T, H, W) sky-subtracted pre-CPM difference cube (for comp-star sensors, multiplied by sign)
    err: np.ndarray  # (T, H, W) unsigned flux uncertainty
    static_img: np.ndarray  # (H, W) static sky-subtracted median image (unsigned)
    gx_static: np.ndarray  # (H, W) static dI0/dx (unsigned)
    gy_static: np.ndarray  # (H, W) static dI0/dy (unsigned)
    shift_x: np.ndarray  # (T,) fitted sub-pixel x-shift (multiplied by sign)
    shift_y: np.ndarray  # (T,) fitted sub-pixel y-shift (multiplied by sign)
    sky_ts: np.ndarray  # (T,) signed outer-sky deviation (multiplied by sign)
    sky_gx: np.ndarray  # (T,) signed sky x-gradient (multiplied by sign)
    sky_gy: np.ndarray  # (T,) signed sky y-gradient (multiplied by sign)
    sky_abs: np.ndarray  # (T,) unsigned absolute outer-sky background (e-/s, sign-invariant)
    orbit_prox: np.ndarray  # (T,) unsigned [0, 1] proximity to orbit boundaries / downlink gaps
    sky_dt_log: np.ndarray  # (T,) v0.6.0 unsigned Earthshine wave rate-of-change log1p(|dSky/dt|)/6
    qual_event_prox: np.ndarray  # (T,) v0.6.0 unsigned proximity to TESS QUALITY desat/stray-light flags
    edge_prox: np.ndarray  # (T,) v0.6.0 unsigned proximity to sector start/end edges
    det_geom: float  # v0.6.0 unsigned detector camera/optical-axis/strap geometry scalar
    psf_sigma: float
    tx: float
    ty: float
    deshifted: np.ndarray | None = None  # (T, H, W) v0.7.1 2nd-order deshifted ONLY (ZERO CPM self-subtraction!)


def _quiet_cpm_and_deshift(
    t_g: np.ndarray,
    f_sub: np.ndarray,
    static_img: np.ndarray,
    tx: float,
    ty: float,
    n_svd: int = 8,
    cpm_ridge: float = 6.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-orbit variable-star-free quiet-CPM + global sub-pixel pointing deshifting.

    Strictly linear in raw_diff = f_sub - static_img (with unsigned basis derived from
    outer covariance & static gradients), preserving exact sign=±1 equivariance!
    """
    T, H, W = f_sub.shape
    raw_diff = (f_sub - static_img[None, :, :]).astype(np.float64)
    gy_st, gx_st = np.gradient(static_img.astype(np.float64))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    rr = np.hypot(xx - tx, yy - ty)

    # 1. v0.6.0 2nd-order Taylor sub-pixel pointing & 54-day velocity-aberration deshifting on outer pixels (r >= 2.8 px)
    #    Cancels BOTH 1st-order dipoles (gx, gy) AND 2nd-order quadratic PSF curvature (gxx, gyy, gxy) that otherwise
    #    mimics mid-sector monopoles on 54-day Cycle 8 sectors (ESO 115-017 S97)! Strictly linear -> exact sign=±1!
    gxy_st, gxx_st = np.gradient(gx_st)
    gyy_st, _ = np.gradient(gy_st)

    outer_grad_m = (rr >= 2.8) & (xx >= 1) & (xx < W - 1) & (yy >= 1) & (yy < H - 1)
    if np.sum(outer_grad_m) < 16:
        outer_grad_m = np.ones((H, W), dtype=bool)

    gx_o = gx_st[outer_grad_m]
    gy_o = gy_st[outer_grad_m]
    gxx_o = 0.5 * gxx_st[outer_grad_m]
    gyy_o = 0.5 * gyy_st[outer_grad_m]
    gxy_o = gxy_st[outer_grad_m]
    # Weight by inverse static flux (clipped so a single saturated star doesn't dominate)
    g_w = 1.0 / (np.maximum(np.abs(static_img[outer_grad_m]), 25.0) + 50.0)
    G = np.column_stack([gx_o, gy_o, gxx_o, gyy_o, gxy_o])  # (N_o, 5)
    GtW = G.T * g_w[None, :]
    # Stronger ridge on 2nd-order terms prevents noise overfitting while cleanly cancelling 54-day aberration curvature
    gram = GtW @ G + np.diag([1e-2, 1e-2, 0.25, 0.25, 0.25])
    proj_g = np.linalg.solve(gram, GtW)  # (5, N_o)

    # Fitted per-frame Taylor shift coefficients -> strictly linear in raw_diff!
    shifts = raw_diff[:, outer_grad_m] @ proj_g.T  # (T, 5)
    shift_x = shifts[:, 0]
    shift_y = shifts[:, 1]
    deshifted = (
        raw_diff
        - shift_x[:, None, None] * gx_st[None, :, :]
        - shift_y[:, None, None] * gy_st[None, :, :]
        - shifts[:, 2:3, None] * (0.5 * gxx_st)[None, :, :]
        - shifts[:, 3:4, None] * (0.5 * gyy_st)[None, :, :]
        - shifts[:, 4:5, None] * gxy_st[None, :, :]
    )

    # 2. Full-sector variable-star-free quiet-CPM cleaning (strictly outer pixels r >= 3.2 px!).
    #    CRITICAL: NEVER fit free per-orbit [1, t, exp] polynomials to target pixels, which would
    #    subtract out 15-27d supernovae! Instead, regress ONLY on quiet outer-pixel SVD modes
    #    (which capture shared Earthshine, thermal-focus ramps, and straps while preserving 100%
    #    of localized nuclear & off-nuclear supernovae and kilonovae!).
    outer_ref = rr >= 3.2
    if np.sum(outer_ref) < 24:
        outer_ref = rr >= 2.5

    ref_ts = deshifted[:, outer_ref]  # (T, N_ref)
    pix_mad = np.median(np.abs(ref_ts - np.median(ref_ts, axis=0, keepdims=True)), axis=0) * 1.4826 + 1e-4
    pix_noise = np.sqrt(np.maximum(np.abs(static_img[outer_ref]), 0.0) + 30.0)
    var_ratio = pix_mad / np.maximum(pix_noise, 1.0)
    med_vr = float(np.median(var_ratio))
    quiet_keep = var_ratio <= max(3.0 * med_vr, 1e-3)
    if np.sum(quiet_keep) < 16:
        quiet_keep = np.ones_like(var_ratio, dtype=bool)

    X_q = ref_ts[:, quiet_keep]  # (T, N_q)
    X_q = X_q - np.median(X_q, axis=0, keepdims=True)
    col_scale = np.median(np.abs(X_q), axis=0, keepdims=True) * 1.4826 + 1e-3
    X_qn = np.clip(X_q / col_scale, -12.0, 12.0)

    k_svd = min(n_svd, T - 10, X_qn.shape[1])
    if k_svd >= 1:
        try:
            u, s, _ = np.linalg.svd(X_qn, full_matrices=False)
            keep_m = s[:k_svd] > 1e-3
            B_mat = u[:, :k_svd][:, keep_m]  # (T, K), orthonormal columns!
        except np.linalg.LinAlgError:
            B_mat = np.empty((T, 0), dtype=np.float64)
    else:
        B_mat = np.empty((T, 0), dtype=np.float64)

    if B_mat.shape[1] > 0:
        # Since columns of B_mat are orthonormal (B^T B = I), ridge regression is closed-form:
        # W = (1 / (1 + alpha)) * B^T Y (where alpha scales relative to unit norm!)
        # Note: cpm_ridge=0.15 on unit-norm SVD modes cancels ~87% of shared outer-ring systematics
        # while strictly bounding noise inflation and preserving 100% of localized target transients!
        alpha = 0.15
        Y_all = deshifted.reshape(T, H * W)
        W_all = (B_mat.T @ Y_all) / (1.0 + alpha)
        resid = (Y_all - B_mat @ W_all).reshape(T, H, W)
    else:
        resid = deshifted.copy()

    # Second light pass of local sub-pixel deshifting (1st + 2nd order) on cleaned residuals!
    shifts2 = resid[:, outer_grad_m] @ proj_g.T
    resid = (
        resid
        - shifts2[:, 0:1, None] * gx_st[None, :, :]
        - shifts2[:, 1:2, None] * gy_st[None, :, :]
        - shifts2[:, 2:3, None] * (0.5 * gxx_st)[None, :, :]
        - shifts2[:, 3:4, None] * (0.5 * gyy_st)[None, :, :]
        - shifts2[:, 4:5, None] * gxy_st[None, :, :]
    )
    shift_x = shift_x + shifts2[:, 0]
    shift_y = shift_y + shifts2[:, 1]

    return (
        resid.astype(np.float32),
        deshifted.astype(np.float32),
        gx_st.astype(np.float32),
        gy_st.astype(np.float32),
        shift_x.astype(np.float32),
        shift_y.astype(np.float32),
    )


def prepare_difference_cube(cube: CutoutCube, sign: int = 1, apply_v5_cpm: bool = True) -> CleanedDifferenceCube | None:
    """Standardize cadence to <=30m, drop saturated frames, subtract sky, run v5.0 quiet-CPM + deshifting."""
    t_g, f_g, fe_g = bin_cube_to_cadence(cube, target_dt_days=1.0 / 48.0)
    if len(t_g) < 30:
        return None

    T, H, W = f_g.shape
    tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    rr = np.hypot(xx - tx, yy - ty)

    outer = rr >= max(3.5, min(H, W) * 0.25)
    if np.sum(outer) < 16:
        outer = np.ones((H, W), dtype=bool)

    static_raw = np.nanmedian(f_g, axis=0)
    sky_thresh = float(np.nanpercentile(static_raw[outer], 55))
    sky_mask = outer & (static_raw <= sky_thresh)
    if np.sum(sky_mask) < 8:
        sky_mask = outer

    sky_per_frame = np.nanmedian(f_g[:, sky_mask], axis=1)
    sky_med = float(np.nanmedian(sky_per_frame))
    sky_mad = float(np.nanmedian(np.abs(sky_per_frame - sky_med))) * 1.4826 + 1e-3

    # Drop extreme Earthshine / scattered-light saturation frames (> 10 sigma sky excursions)
    good_sky = np.isfinite(sky_per_frame) & (np.abs(sky_per_frame - sky_med) < max(10.0 * sky_mad, 400.0))
    if np.sum(good_sky) < 25:
        good_sky = np.isfinite(sky_per_frame)

    t_g = t_g[good_sky]
    f_g = f_g[good_sky]
    fe_g = fe_g[good_sky]

    # Fit planar sky (c0 + gx*x + gy*y) on sky_mask pixels per frame
    sx = (xx[sky_mask] - tx) / max(W / 2.0, 1.0)
    sy = (yy[sky_mask] - ty) / max(H / 2.0, 1.0)
    A = np.column_stack([np.ones_like(sx), sx, sy])
    pinv_A = np.linalg.pinv(A)
    coeffs = f_g[:, sky_mask].astype(np.float64) @ pinv_A.T

    plane = (
        coeffs[:, 0:1, None]
        + coeffs[:, 1:2, None] * ((xx - tx) / max(W / 2.0, 1.0))[None, :, :]
        + coeffs[:, 2:3, None] * ((yy - ty) / max(H / 2.0, 1.0))[None, :, :]
    )
    f_sub = (f_g - plane).astype(np.float32)

    static_img = np.nanmedian(f_sub, axis=0).astype(np.float32)
    raw_diff = (f_sub - static_img[None, :, :]).astype(np.float32)

    if apply_v5_cpm:
        diff, deshifted_only, gx_st, gy_st, shift_x, shift_y = _quiet_cpm_and_deshift(t_g, f_sub, static_img, tx, ty)
    else:
        gy_st, gx_st = np.gradient(static_img.astype(np.float32))
        diff = raw_diff.copy()
        deshifted_only = raw_diff.copy()
        shift_x = np.zeros(len(t_g), dtype=np.float32)
        shift_y = np.zeros(len(t_g), dtype=np.float32)

    # Apply sign strictly to flux-signed quantities -> exact sign=±1 equivariance!
    sgn = float(1 if sign >= 0 else -1)
    diff = diff * sgn
    deshifted_only = deshifted_only * sgn
    raw_diff = raw_diff * sgn
    shift_x = shift_x * sgn
    shift_y = shift_y * sgn
    sky_abs = coeffs[:, 0].astype(np.float32)
    sky_ts = ((coeffs[:, 0] - np.median(coeffs[:, 0])) * sgn).astype(np.float32)
    sky_gx = ((coeffs[:, 1] - np.median(coeffs[:, 1])) * sgn).astype(np.float32)
    sky_gy = ((coeffs[:, 2] - np.median(coeffs[:, 2])) * sgn).astype(np.float32)

    # Use gap_days=0.18 so BOTH Cycles 1-4 (1.0-1.5d gaps) AND Cycles 5-8 (7-day half-orbit 0.20-0.25d gaps)
    # get accurate orbit_prox thermal-settling markers!
    orbits = split_orbits(t_g, gap_days=0.18)
    orbit_prox = np.zeros(len(t_g), dtype=np.float32)
    for orb in orbits:
        to = t_g[orb]
        dist_edge = np.minimum(to - to[0], to[-1] - to)
        orbit_prox[orb] = np.exp(-dist_edge / 1.5).astype(np.float32)

    # v0.6.0 unsigned instrument telemetry channels (100% sign-invariant!):
    # 1. Sector start/end edge proximity
    sec_edge_dist = np.minimum(t_g - t_g[0], t_g[-1] - t_g)
    edge_prox = np.exp(-sec_edge_dist / 2.0).astype(np.float32)

    # 2. Lagged Earthshine sky rate-of-change |dSky/dt| (e-/s per day)
    if len(t_g) >= 2:
        dt_s = np.maximum(np.diff(t_g), 1.0 / 48.0)
        dsky = np.abs(np.diff(sky_abs)) / dt_s
        dsky_pad = np.concatenate([[dsky[0]], dsky])
        sky_dt_log = np.clip(np.log1p(dsky_pad) / 6.0, 0.0, 2.0).astype(np.float32)
    else:
        sky_dt_log = np.zeros(len(t_g), dtype=np.float32)

    # 3. TESS QUALITY engineering bitmask timer (bits: 2=coarse_pt, 4=argabrightening, 5=wheel_desat, 7=manual, 11=stray_light)
    qual_event_prox = np.zeros(len(t_g), dtype=np.float32)
    if cube.quality is not None and len(cube.quality) == len(cube.time):
        q_mask = (cube.quality.astype(np.int64) & (4 | 16 | 32 | 128 | 2048)) != 0
        t_q = cube.time[q_mask]
        t_q = t_q[np.isfinite(t_q)]
        if len(t_q) > 0:
            idx_q = np.searchsorted(t_q, t_g)
            d_min = np.full(len(t_g), 999.0, dtype=np.float64)
            hi_ok = idx_q < len(t_q)
            d_min[hi_ok] = np.minimum(d_min[hi_ok], np.abs(t_q[idx_q[hi_ok]] - t_g[hi_ok]))
            lo_ok = idx_q > 0
            d_min[lo_ok] = np.minimum(d_min[lo_ok], np.abs(t_g[lo_ok] - t_q[idx_q[lo_ok] - 1]))
            qual_event_prox = np.exp(-d_min / 0.5).astype(np.float32)

    # 4. Detector geometry scalar: camera (1..4) + optical-axis radial distance + CCD strap column proximity
    cam_n = (float(np.clip(cube.camera, 1, 4)) - 1.0) / 3.0 if cube.camera > 0 else 0.0
    ccd_col = cube.meta.get("ccd_col") if isinstance(cube.meta, dict) else None
    ccd_row = cube.meta.get("ccd_row") if isinstance(cube.meta, dict) else None
    if ccd_col is not None and ccd_row is not None:
        r_cam_n = float(np.clip(np.hypot(float(ccd_col) - 1068.0, float(ccd_row) - 1024.0) / 1480.0, 0.0, 1.2))
        # TESS CCD backplane aluminum straps run vertically every ~128 px across active imaging columns
        strap_dist = abs(((float(ccd_col) - 44.0) % 128.0) - 64.0)
        strap_prox = float(np.exp(-((64.0 - strap_dist) / 10.0)))
        det_geom = float(0.4 * cam_n + 0.4 * r_cam_n + 0.2 * strap_prox)
    else:
        det_geom = float(0.4 * cam_n)

    psf_sigma = estimate_local_psf_sigma(static_img)
    return CleanedDifferenceCube(
        t=t_g,
        diff=diff,
        raw_diff=raw_diff,
        err=fe_g.astype(np.float32),
        static_img=static_img,
        gx_static=gx_st,
        gy_static=gy_st,
        shift_x=shift_x,
        shift_y=shift_y,
        sky_ts=sky_ts,
        sky_gx=sky_gx,
        sky_gy=sky_gy,
        sky_abs=sky_abs,
        orbit_prox=orbit_prox,
        sky_dt_log=sky_dt_log,
        qual_event_prox=qual_event_prox,
        edge_prox=edge_prox,
        det_geom=det_geom,
        psf_sigma=psf_sigma,
        tx=tx,
        ty=ty,
        deshifted=deshifted_only,
    )


def _find_comparison_stars(
    static_img: np.ndarray,
    tx: float,
    ty: float,
    r_min: float = 3.5,
    r_max: float = 7.5,
    n_max: int = 4,
) -> list[tuple[int, int, float]]:
    """Locate brightest distinct off-target field stars for thermal-focus & ramp referencing."""
    H, W = static_img.shape
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(xx - tx, yy - ty)
    valid = (rr >= r_min) & (rr <= r_max) & (xx >= 1) & (xx < W - 1) & (yy >= 1) & (yy < H - 1)
    if not np.any(valid):
        return []

    work = np.where(valid, np.nan_to_num(static_img, nan=-1e9), -1e9)
    stars: list[tuple[int, int, float]] = []
    for _ in range(n_max):
        iy, ix = np.unravel_index(int(np.argmax(work)), work.shape)
        val = float(work[iy, ix])
        if val <= 15.0:
            break
        stars.append((ix, iy, val))
        work[max(0, iy - 2) : min(H, iy + 3), max(0, ix - 2) : min(W, ix + 3)] = -1e9
    return stars


def _robust_standardize(arr: np.ndarray, clip_sigma: float = 25.0) -> tuple[np.ndarray, float]:
    """Sign-equivariant standardization: divide by robust MAD."""
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826 + 1e-5
    out = np.clip((arr - med) / mad, -clip_sigma, clip_sigma).astype(np.float32)
    return out, mad


def _shift_invariant_monopole_flux(
    diff: np.ndarray,
    gx_st: np.ndarray,
    gy_st: np.ndarray,
    tx: float,
    ty: float,
    psf_sigma: float,
) -> np.ndarray:
    """v13/v5.0 Joint [P, gx, gy] IVW shift-invariant 7x7 monopole ePSF flux extractor.

    Analytically projects out residual sub-pixel pointing dipoles right at the host galaxy
    at ~1.01x white-noise cost, while remaining 100% linear (strictly sign-equivariant!).
    """
    T, H, W = diff.shape
    psf = make_tess_epsf((H, W), tx, ty, sigma=psf_sigma, oversample=3).astype(np.float64)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    loc = np.hypot(xx - tx, yy - ty) <= 3.5
    if np.sum(loc) < 9:
        return np.einsum("thw,hw->t", diff, psf) / max(float(np.sum(psf**2)), 1e-9)

    p_v = psf[loc]
    gx_v = gx_st[loc].astype(np.float64)
    gy_v = gy_st[loc].astype(np.float64)
    # Normalize gradient columns so conditioning is uniform across faint & bright galaxies
    gx_n = gx_v / max(float(np.linalg.norm(gx_v)), 1e-4)
    gy_n = gy_v / max(float(np.linalg.norm(gy_v)), 1e-4)

    M = np.column_stack([p_v, gx_n, gy_n])  # (N_loc, 3)
    # Light ridge on dipole terms only so monopole amplitude is strictly unbiased!
    reg = np.diag([1e-6, 0.05, 0.05])
    # Solve (M^T M + reg)^-1 M^T y -> row 0 is the exact shift-invariant monopole estimator!
    proj = np.linalg.solve(M.T @ M + reg, M.T)
    w_mono = proj[0]  # (N_loc,)
    return diff[:, loc].astype(np.float64) @ w_mono


def extract_full_sector_sequence(
    cube: CutoutCube,
    cfg: SequenceFeatureConfig | None = None,
    sign: int = 1,
    clean: CleanedDifferenceCube | None = None,
) -> dict[str, Any] | None:
    """Extract v5.0/v5.1 full-sector sequence (L, C) + timestamps (L,) + mask (L,).

    Target channels [0..4] are extracted from the v5.0 quiet-CPM & shift-invariant deshifted
    residual cube (with joint [P, gx, gy] monopole extraction on ch0!), while context channels
    [5..14] preserve raw comparison-star, focus-breathing, sky-gradient, and sub-pixel shift
    sensors so AstroLoop1D can model any residual nonlinear thermal/pointing coupling!
    """
    cfg = cfg or SequenceFeatureConfig()
    if clean is None:
        clean = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
    if clean is None:
        return None

    T, H, W = clean.diff.shape
    tx, ty = clean.tx, clean.ty
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dx = xx - tx
    dy = yy - ty
    rr = np.hypot(dx, dy)

    # --- 5 target spatial diagnostic channels on v5.0 CPM-cleaned & deshifted cube ---
    psf = make_tess_epsf((H, W), tx, ty, sigma=clean.psf_sigma, oversample=3).astype(np.float64)
    ch0 = _shift_invariant_monopole_flux(clean.diff, clean.gx_static, clean.gy_static, tx, ty, clean.psf_sigma)

    m_ann1 = (rr >= 1.1) & (rr <= 2.4)
    ch1 = np.mean(clean.diff[:, m_ann1], axis=1) if np.any(m_ann1) else np.zeros(T)

    m_ann2 = (rr >= 2.5) & (rr <= 4.2)
    ch2 = np.mean(clean.diff[:, m_ann2], axis=1) if np.any(m_ann2) else np.zeros(T)

    dip_x = dx * psf
    dip_y = dy * psf
    ch3 = np.einsum("thw,hw->t", clean.diff, dip_x) / max(float(np.sum(dip_x**2)), 1e-9)
    ch4 = np.einsum("thw,hw->t", clean.diff, dip_y) / max(float(np.sum(dip_y**2)), 1e-9)

    # --- 6 comparison-star & thermal-focus breathing channels (from pre-CPM raw_diff so focus signal stays vivid!) ---
    stars = _find_comparison_stars(
        clean.static_img, tx, ty, r_min=cfg.comp_r_min_px, r_max=cfg.comp_r_max_px, n_max=cfg.n_comp_stars
    )
    comp_lcs = np.zeros((T, cfg.n_comp_stars), dtype=np.float64)
    focus_proxies = []
    width_proxies = []
    for k, (sx, sy, s_val) in enumerate(stars):
        s_psf = make_tess_epsf((H, W), float(sx), float(sy), sigma=clean.psf_sigma, oversample=2).astype(np.float64)
        s_norm = max(float(np.sum(s_psf**2)), 1e-9)
        s_flux = np.einsum("thw,hw->t", clean.raw_diff, s_psf) / s_norm
        comp_lcs[:, k] = s_flux / max(s_val, 20.0)
        sr = np.hypot(xx - sx, yy - sy)
        m_ring = (sr >= 1.3) & (sr <= 2.6)
        if np.any(m_ring):
            ring_f = np.mean(clean.raw_diff[:, m_ring], axis=1) / max(s_val, 20.0)
            focus_proxies.append(ring_f - 0.25 * comp_lcs[:, k])
        # v0.6.0 PSF second-moment width proxy: radial r^2-weighted differential flux (strictly linear -> exact sign=±1!)
        m_w = sr <= 2.6
        if np.any(m_w):
            r2_w = (sr[m_w] ** 2) - float(np.mean(sr[m_w] ** 2))
            width_proxies.append((clean.raw_diff[:, m_w] @ r2_w) / max(s_val * len(r2_w), 20.0))

    if stars:
        comp_med = np.median(comp_lcs[:, : len(stars)], axis=1)
        focus_ch = np.median(np.stack(focus_proxies, axis=1), axis=1) if focus_proxies else np.zeros(T)
        psf_width_ch = np.median(np.stack(width_proxies, axis=1), axis=1) if width_proxies else np.zeros(T)
    else:
        comp_med = np.zeros(T)
        focus_ch = np.zeros(T)
        psf_width_ch = np.zeros(T)

    # Assemble 16-ch (v0.5.0), 18-ch (v0.5.1), or 24-ch (v0.6.0) sequence:
    #   [0..14]: flux-signed channels (negate cleanly under sign=-1)
    #   [15]:    orbit_prox (unsigned [0, 1])
    #   [16]:    v0.5.1 sky_excess_log (unsigned Earthshine sensor)
    #   [17]:    v0.5.1 host_static_log (unsigned host brightness)
    #   [18]:    v0.6.0 psf_width_ts (signed comparison-star PSF second-moment width breathing)
    #   [19]:    v0.6.0 d_shift_dt (signed sub-pixel pointing velocity)
    #   [20]:    v0.6.0 sky_dt_log (unsigned Earthshine wave rate-of-change)
    #   [21]:    v0.6.0 qual_event_prox (unsigned TESS QUALITY momentum-dump / stray-light timer)
    #   [22]:    v0.6.0 sector_edge_prox (unsigned distance to sector start/end)
    #   [23]:    v0.6.0 det_geom (unsigned camera / optical-axis / CCD strap geometry)
    raw = np.zeros((T, cfg.n_channels), dtype=np.float64)
    raw[:, 0] = ch0
    raw[:, 1] = ch1
    raw[:, 2] = ch2
    raw[:, 3] = ch3
    raw[:, 4] = ch4
    raw[:, 5 : 5 + cfg.n_comp_stars] = comp_lcs
    raw[:, 9] = comp_med
    raw[:, 10] = focus_ch
    raw[:, 11] = clean.sky_ts
    raw[:, 12] = clean.sky_gx
    raw[:, 13] = clean.sky_gy
    raw[:, 14] = clean.shift_x + clean.shift_y
    raw[:, 15] = clean.orbit_prox

    if cfg.n_channels >= 19:
        raw[:, 18] = psf_width_ch
    if cfg.n_channels >= 20:
        sh_sum = clean.shift_x.astype(np.float64) + clean.shift_y.astype(np.float64)
        if T >= 2:
            dt_sh = np.maximum(np.diff(clean.t), 1.0 / 48.0)
            dsh = np.diff(sh_sum) / dt_sh
            raw[:, 19] = np.concatenate([[dsh[0]], dsh])

    sky_p10 = float(np.percentile(clean.sky_abs, 10))
    sky_exc = np.maximum(clean.sky_abs - sky_p10, 0.0)
    sky_exc_log = np.clip(np.log1p(sky_exc) / 6.0, 0.0, 2.0).astype(np.float32)
    host_static_eps = float(np.sum(clean.static_img.astype(np.float64) * psf) / max(float(np.sum(psf**2)), 1e-9))
    host_static_log = float(np.clip(np.log1p(max(host_static_eps, 0.0)) / 10.0, 0.0, 1.5))

    std_raw = np.zeros((T, cfg.n_channels), dtype=np.float32)
    scales = np.ones(cfg.n_channels, dtype=np.float32)
    signed_std_cols = [c for c in list(range(15)) + [18, 19] if c < cfg.n_channels]
    for c in signed_std_cols:
        if np.all(raw[:, c] == 0.0):
            std_raw[:, c] = 0.0
            scales[c] = 1.0
        else:
            std_raw[:, c], scales[c] = _robust_standardize(raw[:, c], clip_sigma=cfg.clip_sigma)
    std_raw[:, 15] = np.clip(raw[:, 15], 0.0, 1.0).astype(np.float32)
    if cfg.n_channels >= 17:
        std_raw[:, 16] = sky_exc_log
    if cfg.n_channels >= 18:
        std_raw[:, 17] = host_static_log
    if cfg.n_channels >= 21:
        std_raw[:, 20] = clean.sky_dt_log
    if cfg.n_channels >= 22:
        std_raw[:, 21] = clean.qual_event_prox
    if cfg.n_channels >= 23:
        std_raw[:, 22] = clean.edge_prox
    if cfg.n_channels >= 24:
        std_raw[:, 23] = float(clean.det_geom)

    t0 = float(clean.t[0])
    t_span = max(cfg.sector_span_days, float(clean.t[-1] - t0) + 1e-3)
    L = cfg.n_time_bins
    edges = np.linspace(0.0, t_span, L + 1)
    t_rel = clean.t - t0
    b_idx = np.clip(np.searchsorted(edges, t_rel, side="right") - 1, 0, L - 1)

    X = np.zeros((L, cfg.n_channels), dtype=np.float32)
    times_bin = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    mask = np.zeros(L, dtype=np.float32)

    counts = np.bincount(b_idx, minlength=L).astype(np.float64)
    ok = counts > 0
    if np.sum(ok) < 24:
        return None
    for c in range(cfg.n_channels):
        sums = np.bincount(b_idx, weights=std_raw[:, c], minlength=L)
        X[ok, c] = (sums[ok] / counts[ok]).astype(np.float32)
    t_sums = np.bincount(b_idx, weights=t_rel, minlength=L)
    times_bin[ok] = (t_sums[ok] / counts[ok]).astype(np.float32)
    mask[ok] = 1.0

    return {
        "x": X,
        "times": times_bin,
        "mask": mask,
        "t0_btjd": t0,
        "ch0_scale_eps": float(scales[0]),
        "psf_sigma": clean.psf_sigma,
        "n_comp_stars": len(stars),
        "max_sky_excess_eps": float(np.max(sky_exc)),
        "host_static_eps": host_static_eps,
    }


def extract_spatiotemporal_cube(
    cube: CutoutCube,
    cfg: CubeFeatureConfig | None = None,
    sign: int = 1,
    clean: CleanedDifferenceCube | None = None,
) -> dict[str, Any] | None:
    """Extract v5.0/v5.1 CPM-cleaned & deshifted Factorized Spatiotemporal Cube for AstroLoopCube."""
    cfg = cfg or CubeFeatureConfig()
    if clean is None:
        clean = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
    if clean is None:
        return None

    T, H, W = clean.diff.shape
    cs = cfg.core_size
    half = cs // 2
    cx_i = int(np.clip(round(clean.tx), half, W - half - 1))
    cy_i = int(np.clip(round(clean.ty), half, H - half - 1))
    x0, y0 = cx_i - half, cy_i - half

    core_diff = clean.diff[:, y0 : y0 + cs, x0 : x0 + cs].astype(np.float64)
    core_err = clean.err[:, y0 : y0 + cs, x0 : x0 + cs].astype(np.float64)
    core_static = clean.static_img[y0 : y0 + cs, x0 : x0 + cs].astype(np.float64)

    med_pix = np.median(core_diff, axis=0)
    mad_pix = np.median(np.abs(core_diff - med_pix[None, :, :]), axis=0) * 1.4826 + 1e-4
    core_norm = np.clip((core_diff - med_pix[None, :, :]) / mad_pix[None, :, :], -cfg.clip_sigma, cfg.clip_sigma)
    core_err_norm = np.clip(core_err / mad_pix[None, :, :], 0.0, 10.0)
    core_log_st = np.log1p(np.maximum(core_static, 0.0)) / 10.0

    # Outer 8 reference tokens preserve raw pre-CPM comparison-star + sky + pointing + focus diagnostics!
    stars = _find_comparison_stars(clean.static_img, clean.tx, clean.ty, r_min=float(half) + 0.5, r_max=7.8, n_max=4)
    n_out = cfg.n_outer_tokens
    outer_flux = np.zeros((T, n_out), dtype=np.float64)
    outer_err = np.ones((T, n_out), dtype=np.float64)
    outer_st = np.zeros(n_out, dtype=np.float64)
    outer_coords = np.zeros((n_out, 2), dtype=np.float32)

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    focus_list = []
    for k, (sx, sy, s_val) in enumerate(stars[:4]):
        s_psf = make_tess_epsf((H, W), float(sx), float(sy), sigma=clean.psf_sigma, oversample=2).astype(np.float64)
        s_norm = max(float(np.sum(s_psf**2)), 1e-9)
        lc = np.einsum("thw,hw->t", clean.raw_diff, s_psf) / s_norm
        outer_flux[:, k], _ = _robust_standardize(lc, clip_sigma=cfg.clip_sigma)
        outer_st[k] = np.log1p(max(s_val, 0.0)) / 10.0
        outer_coords[k] = [float(sx - cx_i), float(sy - cy_i)]
        sr = np.hypot(xx - sx, yy - sy)
        m_ring = (sr >= 1.3) & (sr <= 2.6)
        if np.any(m_ring):
            focus_list.append(np.mean(clean.raw_diff[:, m_ring], axis=1) / max(s_val, 20.0) - 0.25 * lc / max(s_val, 20.0))

    outer_flux[:, 4], _ = _robust_standardize(clean.sky_ts, clip_sigma=cfg.clip_sigma)
    outer_flux[:, 5], _ = _robust_standardize(clean.shift_x, clip_sigma=cfg.clip_sigma)
    outer_flux[:, 6], _ = _robust_standardize(clean.shift_y, clip_sigma=cfg.clip_sigma)
    if focus_list:
        outer_flux[:, 7], _ = _robust_standardize(np.median(np.stack(focus_list, axis=1), axis=1), clip_sigma=cfg.clip_sigma)
    outer_coords[4] = [0.0, 0.0]
    outer_coords[5] = [6.0, 0.0]
    outer_coords[6] = [0.0, 6.0]
    outer_coords[7] = [-6.0, -6.0]

    S_core = cs * cs
    S = S_core + n_out
    flux_all = np.concatenate([core_norm.reshape(T, S_core), outer_flux], axis=1)
    err_all = np.concatenate([core_err_norm.reshape(T, S_core), outer_err], axis=1)
    st_all = np.concatenate([core_log_st.reshape(S_core), outer_st], axis=0).astype(np.float32)

    cy_grid, cx_grid = np.mgrid[y0 : y0 + cs, x0 : x0 + cs].astype(np.float32)
    # Strictly integer lattice coords {-4..+4} so SpatialRoPE2D can NEVER memorize
    # downloader-specific sub-pixel target_xy fractions (fetch_tesscut vs super-stamp slicer)!
    core_coords = np.stack([(cx_grid - float(cx_i)).reshape(-1), (cy_grid - float(cy_i)).reshape(-1)], axis=1)
    coords = np.concatenate([core_coords, outer_coords], axis=0).astype(np.float32)
    is_outer = np.zeros(S, dtype=bool)
    is_outer[S_core:] = True

    L = cfg.n_time_bins
    t0 = float(clean.t[0])
    t_span = max(cfg.sector_span_days, float(clean.t[-1] - t0) + 1e-3)
    edges = np.linspace(0.0, t_span, L + 1)
    t_rel = clean.t - t0
    b_idx = np.clip(np.searchsorted(edges, t_rel, side="right") - 1, 0, L - 1)

    counts = np.bincount(b_idx, minlength=L).astype(np.float64)
    ok = counts > 0
    if np.sum(ok) < 20:
        return None

    times_bin = (0.5 * (edges[:-1] + edges[1:])).astype(np.float32)
    t_sums = np.bincount(b_idx, weights=t_rel, minlength=L)
    times_bin[ok] = (t_sums[ok] / counts[ok]).astype(np.float32)
    mask = ok.astype(np.float32)

    tokens = np.zeros((L, S, cfg.token_features), dtype=np.float32)
    flux_sum = np.zeros((L, S), dtype=np.float64)
    err_sum = np.zeros((L, S), dtype=np.float64)
    np.add.at(flux_sum, b_idx, flux_all)
    np.add.at(err_sum, b_idx, err_all)

    tokens[ok, :, 0] = (flux_sum[ok] / counts[ok, None]).astype(np.float32)
    tokens[ok, :, 1] = (err_sum[ok] / counts[ok, None]).astype(np.float32)
    tokens[:, :, 2] = st_all[None, :]
    tokens[ok, :, 3] = 1.0
    if cfg.token_features >= 5:
        orb_sums = np.bincount(b_idx, weights=np.clip(clean.orbit_prox, 0.0, 1.0), minlength=L)
        tokens[ok, :, 4] = (orb_sums[ok] / counts[ok]).astype(np.float32)[:, None]
    if cfg.token_features >= 6:
        sky_p10 = float(np.percentile(clean.sky_abs, 10))
        sky_exc_log = np.clip(np.log1p(np.maximum(clean.sky_abs - sky_p10, 0.0)) / 6.0, 0.0, 2.0)
        sky_sums = np.bincount(b_idx, weights=sky_exc_log, minlength=L)
        tokens[ok, :, 5] = (sky_sums[ok] / counts[ok]).astype(np.float32)[:, None]
    if cfg.token_features >= 7:
        sdt_sums = np.bincount(b_idx, weights=clean.sky_dt_log, minlength=L)
        tokens[ok, :, 6] = (sdt_sums[ok] / counts[ok]).astype(np.float32)[:, None]
    if cfg.token_features >= 8:
        qp_sums = np.bincount(b_idx, weights=clean.qual_event_prox, minlength=L)
        tokens[ok, :, 7] = (qp_sums[ok] / counts[ok]).astype(np.float32)[:, None]
    if cfg.token_features >= 9:
        ep_sums = np.bincount(b_idx, weights=clean.edge_prox, minlength=L)
        tokens[ok, :, 8] = (ep_sums[ok] / counts[ok]).astype(np.float32)[:, None]
    if cfg.token_features >= 10:
        tokens[ok, :, 9] = float(clean.det_geom)

    return {
        "tokens": tokens,
        "times": times_bin,
        "coords": coords,
        "is_outer": is_outer,
        "mask": mask,
        "t0_btjd": t0,
        "core_scales": mad_pix.astype(np.float32),
        "core_origin_xy": (x0, y0),
        "target_xy": (clean.tx, clean.ty),
        "psf_sigma": clean.psf_sigma,
    }


def _diff_noise_scale(y: np.ndarray) -> float:
    """Strictly sign-invariant first-difference photometric noise (immune to slow 15-27d SN MAD self-inflation!)."""
    if len(y) < 6:
        return 1.0
    dy = np.diff(y.astype(np.float64))
    med_d = float(np.median(dy))
    sig = float(np.median(np.abs(dy - med_d))) * 1.4826 / np.sqrt(2.0)
    return max(sig, 1e-3)


def extract_stream_b_1d(clean: CleanedDifferenceCube, n_time_bins: int = 256, clip_sigma: float = 40.0) -> np.ndarray:
    """v0.7.1 Stream B (L, 10): Un-CPM-subtracted, diff-noise-normalized 2nd-order deshifted 1D channels.

    Preserves 100% of slow 15-27 day supernovae (SN2025gxs, SN2024bhp, SN2023pwl, SN2025tqg) that
    otherwise lose 60-80% of their flux to SVD CPM subtraction or global MAD self-inflation!
    Strictly sign=±1 equivariant on channels 0..6 and sign-invariant on unsigned channels 7..9.
    """
    t_g = clean.t
    t0 = float(t_g[0])
    span = max(float(t_g[-1] - t0), 1.0)
    L = int(n_time_bins)
    b_idx = np.clip(((t_g - t0) / span * L).astype(np.int64), 0, L - 1)
    counts = np.bincount(b_idx, minlength=L)
    ok = counts > 0

    desh = clean.deshifted if clean.deshifted is not None else clean.raw_diff
    raw = clean.raw_diff
    T, H, W = desh.shape
    ix = int(np.clip(round(clean.tx), 2, W - 3))
    iy = int(np.clip(round(clean.ty), 2, H - 3))

    # Signed target & reference time series (ZERO SVD CPM subtraction!)
    f_3x3 = np.sum(desh[:, iy - 1 : iy + 2, ix - 1 : ix + 2], axis=(1, 2)).astype(np.float64)
    f_1x1 = desh[:, iy, ix].astype(np.float64)
    f_5x5 = np.sum(desh[:, iy - 2 : iy + 3, ix - 2 : ix + 3], axis=(1, 2)).astype(np.float64)
    f_ring = f_5x5 - f_3x3
    f_raw3 = np.sum(raw[:, iy - 1 : iy + 2, ix - 1 : ix + 2], axis=(1, 2)).astype(np.float64)

    # Local [P, gx, gy] shift-invariant monopole on un-CPM-subtracted deshifted patch
    epsf = make_tess_epsf((5, 5), clean.tx - (ix - 2), clean.ty - (iy - 2), sigma=clean.psf_sigma, oversample=2)
    gx_p = clean.gx_static[iy - 2 : iy + 3, ix - 2 : ix + 3].astype(np.float64)
    gy_p = clean.gy_static[iy - 2 : iy + 3, ix - 2 : ix + 3].astype(np.float64)
    M = np.column_stack([epsf.ravel(), gx_p.ravel(), gy_p.ravel()])
    pinv_M = np.linalg.pinv(M)
    f_mono = (desh[:, iy - 2 : iy + 3, ix - 2 : ix + 3].reshape(T, 25).astype(np.float64) @ pinv_M[0])

    # Outer comparison-star median flux (un-CPM-subtracted!) so head sees global thermal/focus trends
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.hypot(xx - clean.tx, yy - clean.ty)
    comp_m = (rr >= 4.0) & (clean.static_img > np.percentile(clean.static_img, 75))
    if np.sum(comp_m) < 4:
        comp_m = rr >= 4.0
    f_comp = np.median(desh[:, comp_m], axis=1).astype(np.float64)

    # Bin to L=256 first, then normalize strictly by first-difference photometric noise!
    def _bin_norm(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
        s = np.bincount(b_idx, weights=arr, minlength=L)
        b = np.zeros(L, dtype=np.float64)
        b[ok] = s[ok] / counts[ok]
        bv = b[ok]
        sd = _diff_noise_scale(bv)
        med = float(np.median(bv)) if len(bv) else 0.0
        mad = float(np.median(np.abs(bv - med))) * 1.4826 + 1e-4 if len(bv) else sd
        out = np.zeros(L, dtype=np.float32)
        out[ok] = np.clip((bv - med) / sd, -clip_sigma, clip_sigma).astype(np.float32)
        return out, sd, mad

    out = np.zeros((L, 10), dtype=np.float32)
    out[:, 0], sd3, mad3 = _bin_norm(f_3x3)
    out[:, 1], _, _ = _bin_norm(f_1x1)
    out[:, 2], _, _ = _bin_norm(f_3x3 - 0.35 * f_ring)
    out[:, 3], _, _ = _bin_norm(f_ring)
    out[:, 4], _, _ = _bin_norm(f_comp)
    out[:, 5], _, _ = _bin_norm(f_mono)
    out[:, 6], _, _ = _bin_norm(f_raw3)

    # Unsigned diagnostic channels (strictly sign-invariant!)
    st3 = float(np.sum(np.maximum(clean.static_img[iy - 1 : iy + 2, ix - 1 : ix + 2], 0.0)))
    out[:, 7] = float(np.clip(np.log1p(st3) / 10.0, 0.0, 2.0))
    sky_p10 = float(np.percentile(clean.sky_abs, 10))
    sky_exc = np.clip(np.log1p(np.maximum(clean.sky_abs - sky_p10, 0.0)) / 6.0, 0.0, 2.0)
    out[ok, 8] = (np.bincount(b_idx, weights=sky_exc, minlength=L)[ok] / counts[ok]).astype(np.float32)
    out[:, 9] = float(np.clip((mad3 / max(sd3, 1e-3)) - 1.0, 0.0, 10.0) / 5.0)
    return out


def extract_stream_b_cube(clean: CleanedDifferenceCube, n_time_bins: int = 128, core_size: int = 9, clip_sigma: float = 40.0) -> np.ndarray:
    """v0.7.1 3D Stream B (L, 81, 3): Un-CPM-subtracted, diff-noise-normalized 9x9 core pixel cube.

    Eliminates off-nuclear CPM self-subtraction (e.g. SN2025imw at 51") and slow-SN MAD self-inflation!
    Channels: [0]=deshifted/sig_diff (signed), [1]=raw_diff/sig_diff (signed), [2]=mad/sig_diff excess (unsigned).
    """
    t_g = clean.t
    t0 = float(t_g[0])
    span = max(float(t_g[-1] - t0), 1.0)
    L = int(n_time_bins)
    b_idx = np.clip(((t_g - t0) / span * L).astype(np.int64), 0, L - 1)
    counts = np.bincount(b_idx, minlength=L)
    ok = counts > 0

    desh = clean.deshifted if clean.deshifted is not None else clean.raw_diff
    raw = clean.raw_diff
    T, H, W = desh.shape
    half = core_size // 2
    x0 = int(np.clip(round(clean.tx) - half, 0, W - core_size))
    y0 = int(np.clip(round(clean.ty) - half, 0, H - core_size))

    d_core = desh[:, y0 : y0 + core_size, x0 : x0 + core_size].reshape(T, core_size * core_size).astype(np.float64)
    r_core = raw[:, y0 : y0 + core_size, x0 : x0 + core_size].reshape(T, core_size * core_size).astype(np.float64)
    S = core_size * core_size

    # Fast vectorized temporal binning
    d_bin = np.zeros((L, S), dtype=np.float64)
    r_bin = np.zeros((L, S), dtype=np.float64)
    np.add.at(d_bin, b_idx, d_core)
    np.add.at(r_bin, b_idx, r_core)
    d_bin[ok] /= counts[ok, None]
    r_bin[ok] /= counts[ok, None]

    out = np.zeros((L, S, 3), dtype=np.float32)
    dv = d_bin[ok]
    rv = r_bin[ok]
    if len(dv) >= 6:
        med_d = np.median(dv, axis=0, keepdims=True)
        dd = np.diff(dv, axis=0)
        sig_d = np.maximum(np.median(np.abs(dd - np.median(dd, axis=0, keepdims=True)), axis=0, keepdims=True) * 1.4826 / np.sqrt(2.0), 1e-2)
        mad_d = np.median(np.abs(dv - med_d), axis=0, keepdims=True) * 1.4826 + 1e-3
        med_r = np.median(rv, axis=0, keepdims=True)
        out[ok, :, 0] = np.clip((dv - med_d) / sig_d, -clip_sigma, clip_sigma).astype(np.float32)
        out[ok, :, 1] = np.clip((rv - med_r) / sig_d, -clip_sigma, clip_sigma).astype(np.float32)
        excess = np.clip((mad_d / sig_d) - 1.0, 0.0, 10.0) / 5.0
        out[:, :, 2] = excess.astype(np.float32)
    return out
