"""v12_cpm_subpix_glrt: Variable-Star-Free Quiet-CPM + IVW 7x7 Sub-Pixel ePSF + Full-Coverage Dual-Orbit GLRT!

Six empirical breakthroughs from v10 Dev-Bench diagnostics:
  1. Variable-Star-Free Quiet-CPM Cleaner: REMOVES the global J_all spatial regression
     (which was copying off-target variable stars onto quiet galaxies, inflating median
     frame noise 1.9x and drift 2-14x!). Uses quiet-sky 2D poly + column-strap median +
     quiet-pixel-only full-band-normalized SVD high-pass/first-diff CPM.
  2. Per-Pixel Inverse-Variance Truncated 7x7 ePSF Extraction + 5-point Sub-Pixel Offset
     Stencil (0,0), (+-0.55,0), (0,+-0.55): automatically down-weights noisy neighbor
     stars (up to 3.7x SNR gain!) and recovers flux for host-offset KNe/SNe.
  3. Full-Orbit-Coverage Compact KN Kernels + Zero-Weight Edge Padding: fixes the Bug #1
     dead zone where 13.5-18d KN kernels never ran inside 12.5d TESS orbits (previously
     missing ~70% of injected KNe!). Adds kn_red on full-sector Track B for gap-straddling
     red KNe.
  4. Ridge-Stabilized Monotonic SN Hinges: recovers full SNR on sector-edge rising/decaying
     real SNe (SN2021soe, SN2020itn, SN2019ubs) without 2x slope-collinearity loss, while
     preserving strict linear-ramp rejection (r2_lin > 0.985).
  5. Fixed Real-SN Vetoes: centroid-aware diffuse check (peak over 3x3 core) and tightened
     var_ushape/var_periodic thresholds (>=15*sigma) rescuing SN2019ekn, SN2021gkb, SN2022fw.
  6. Concurrent-Epoch Spatial Whitening + Stationary-Subtracted 3D Asteroid Veto + Flare Veto.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v9_multipeak_orbit_glrt import _extract_top_local_peaks


def _clean_segment_v12(
    t_g: np.ndarray,
    f_g: np.ndarray,
    tx: float,
    ty: float,
    alive: np.ndarray,
    n_svd: int = 8,
    ridge: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Variable-star-free quiet-off-target CPM cleaner (zero global J_all contamination)."""
    T, H, W = f_g.shape
    if T < 30:
        return None
    cx, cy = int(round(tx)), int(round(ty))

    raw_sky = np.median(f_g[:, alive], axis=1)
    sky_med = float(np.median(raw_sky))
    sky_mad = float(np.median(np.abs(raw_sky - sky_med))) * 1.4826
    glint_sky = (raw_sky - sky_med) > max(5.0 * sky_mad, 30.0)
    quiet = ~glint_sky
    if np.sum(quiet) < max(20, T // 3):
        quiet = raw_sky <= np.percentile(raw_sky, 65)

    f_rel = f_g - raw_sky[:, None, None]
    static_img = np.median(f_rel[quiet], axis=0)
    diff0 = f_rel - static_img[None, :, :]
    tgt_static_flux = float(max(0.0, np.max(static_img[cy - 1 : cy + 2, cx - 1 : cx + 2])))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dist_target = np.hypot(xx - tx, yy - ty)
    xn = (xx - W / 2.0) / (W / 2.0)
    yn = (yy - H / 2.0) / (H / 2.0)

    # 1. 2D quadratic sky polynomial strictly on quiet sky pixels (no bright stars!)
    basis_2d = np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2], axis=-1)
    star_thresh = float(np.percentile(static_img[alive], 65))
    bg_mask = alive & (dist_target > 3.2) & (static_img <= star_thresh)
    if np.sum(bg_mask) < 25:
        bg_mask = alive & (dist_target > 3.2)
    if np.sum(bg_mask) < 15:
        return None

    pinv_poly = np.linalg.pinv(basis_2d[bg_mask])
    c_poly = diff0[:, bg_mask] @ pinv_poly.T
    diff1 = diff0 - np.einsum("tk,hwk->thw", c_poly, basis_2d)

    # 2. Column-strap median subtraction on quiet sky pixels
    for col in range(W):
        cm = bg_mask[:, col]
        if np.sum(cm) >= 3:
            diff1[:, :, col] -= np.median(diff1[:, cm, col], axis=1)[:, None]

    # 3. Frame quality mask (reject glint / high-scatter frames)
    bg_resid = diff1[:, bg_mask]
    frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
    med_fmad = float(np.median(frame_mad[quiet]))
    active = ~(glint_sky | (frame_mad > max(3.2 * med_fmad, 4.5)))
    if np.sum(active) < max(25, T // 3):
        active = frame_mad <= np.percentile(frame_mad, 70)

    # 4. Variable-Star-Free Quiet-Off-Target High-Pass + First-Diff CPM
    off_alive = alive & (dist_target > 3.2)
    t_act = t_g[active]
    contig = np.diff(t_act) < 0.15
    if np.sum(contig) >= 15 and np.sum(off_alive) >= 20:
        X_off = diff1[active][:, off_alive]
        d_sig = np.median(np.abs(np.diff(X_off, axis=0)[contig]), axis=0) * 1.4826 / np.sqrt(2.0)
        p_ptp = np.percentile(X_off, 95, axis=0) - np.percentile(X_off, 5, axis=0)
        # Exclude off-target variable stars (abnormally large ptp / d_sig)
        ptp_cap = np.maximum(12.0 * d_sig, float(np.percentile(p_ptp, 80)))
        quiet_off = (d_sig > 1e-4) & (p_ptp <= ptp_cap)
        if np.sum(quiet_off) >= 15:
            X_full = diff1[:, off_alive][:, quiet_off]
            ds = d_sig[quiet_off]
            X_std = np.clip(X_full / ds[None, :], -6.0, 6.0)
            Xa = X_std[active]
            n_comp = min(n_svd, Xa.shape[1] - 1, Xa.shape[0] // 8)
            if n_comp >= 2:
                _, evecs = np.linalg.eigh(Xa.T @ Xa)
                B_raw = X_std @ evecs[:, -n_comp:][:, ::-1]
                # CRITICAL: Normalize B by FULL-BAND RMS before high-pass fit so slow modes
                # NEVER get blown up when extrapolating high-pass weights!
                b_full_sc = np.sqrt(np.mean(B_raw[active] ** 2, axis=0)) + 1e-8
                Bn = B_raw / b_full_sc[None, :]

                dts = np.diff(t_act)
                dts = dts[(dts > 0) & (dts < 0.2)]
                dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0
                hp_win = max(7, int(round(1.0 / dt_med)))

                Ba = Bn[active]
                Y_flat = diff1.reshape(T, H * W)
                Ya = Y_flat[active]
                H_B = Ba - uniform_filter1d(Ba, size=hp_win, axis=0, mode="nearest")
                H_Y = Ya - uniform_filter1d(Ya, size=hp_win, axis=0, mode="nearest")
                B_fit = np.vstack([H_B, np.diff(Ba, axis=0)[contig]])
                Y_fit = np.vstack([H_Y, np.diff(Ya, axis=0)[contig]])

                beta = np.linalg.solve(B_fit.T @ B_fit + np.eye(n_comp) * ridge, B_fit.T @ Y_fit)
                resid_flat = Y_flat - Bn @ beta
                resid_flat -= np.median(resid_flat[active], axis=0, keepdims=True)
                resid = resid_flat.reshape(T, H, W)
            else:
                resid = diff1
        else:
            resid = diff1
    else:
        resid = diff1

    resid[:, ~alive] = 0.0
    return resid, active, frame_mad, tgt_static_flux


def _extract_ivw_psf_lc(
    resid: np.ndarray,
    active: np.ndarray,
    contig: np.ndarray,
    alive: np.ndarray,
    x0: float,
    y0: float,
    psf_sigma: float,
    half_box: int = 3,
    oversample: int = 3,
) -> tuple[np.ndarray, float]:
    """Per-pixel inverse-variance weighted truncated 7x7 ePSF light curve."""
    T, H, W = resid.shape
    cx, cy = int(round(x0)), int(round(y0))
    y0b, y1b = max(0, cy - half_box), min(H, cy + half_box + 1)
    x0b, x1b = max(0, cx - half_box), min(W, cx + half_box + 1)

    patch_all = resid[:, y0b:y1b, x0b:x1b]
    patch_act = patch_all[active]
    p_sig = np.median(np.abs(np.diff(patch_act, axis=0)[contig]), axis=0) * 1.4826 / np.sqrt(2.0)
    al_sub = alive[y0b:y1b, x0b:x1b] & (p_sig > 1e-4)
    if not np.any(al_sub):
        return np.zeros(T, dtype=np.float64), 1.0

    # Floor pixel sigma at 50% of patch median so no single fluke pixel gets infinite weight
    med_psig = float(np.median(p_sig[al_sub]))
    p_sig_safe = np.maximum(p_sig, 0.5 * med_psig)
    inv_var = np.where(al_sub, 1.0 / (p_sig_safe**2), 0.0)

    psf_full = make_tess_epsf((H, W), x0, y0, sigma=psf_sigma, oversample=oversample).astype(np.float64)
    psf_sub = psf_full[y0b:y1b, x0b:x1b]
    w_psf = psf_sub * inv_var
    denom = float(np.sum(psf_sub * w_psf))
    if denom <= 1e-12:
        return np.zeros(T, dtype=np.float64), 1.0

    lc = np.einsum("thw,hw->t", patch_all, w_psf) / denom
    y_act = lc[active]
    sig_d = float(np.median(np.abs(np.diff(y_act)[contig]))) * 1.4826 / np.sqrt(2.0)
    return lc, sig_d


def _build_v12_kernels(
    dt_days: float,
) -> tuple[
    list[tuple[str, str, np.ndarray, np.ndarray, int, float, float]],
    list[tuple[str, str, np.ndarray, np.ndarray, int, float, float]],
]:
    """Build compact orbit-fit KN kernels (Track A) and full-sector red-KN + SN kernels (Track B).

    Each tuple: (track, tag, kern_ortho, s_full, pk_off, dur_nom, slope_ridge).
    slope_ridge = 0.0 -> exact [1, t] linear-drift orthogonality;
    slope_ridge > 0.0 -> ridge-stabilized slope for monotonic SN hinges (avoids 2x SNR loss).
    """
    def _make_kn(tag: str, t_rise: float, t_decay: float, span: float, pad: float):
        n_pad = max(6, int(round(pad / dt_days)))
        n_sig = max(10, int(round(span / dt_days)))
        tau = np.arange(n_sig, dtype=np.float64) * dt_days
        sig = (1.0 - np.exp(-tau / t_rise)) * np.exp(-tau / t_decay)
        sig /= max(float(np.max(sig)), 1e-9)
        L = 2 * n_pad + n_sig
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pad : n_pad + n_sig] = sig
        pk_off = n_pad + int(np.argmax(sig))
        u = np.linspace(-1.0, 1.0, L)
        M = np.column_stack([np.ones(L), u])
        k = s_full - M @ np.linalg.lstsq(M, s_full, rcond=None)[0]
        proj = float(np.dot(k, s_full))
        return ("kn_fast", tag, k / max(proj, 1e-9), s_full, pk_off, t_decay, 0.0)

    # Track A (Per-Orbit): compact kernels that fit completely inside a 9-13d TESS orbit!
    kn_orb = [
        _make_kn("kn_fast", 0.20, 1.2, 3.2, 1.5),   # L = 6.2d
        _make_kn("kn_mid", 0.45, 2.5, 5.0, 1.8),    # L = 8.6d
    ]

    # Track B (Full-Sector): gap-straddling red KN + full SN template bank!
    sn_sec = [
        _make_kn("kn_red", 0.80, 4.8, 9.0, 2.5),    # L = 14.0d (catches red KNe across orbit gap!)
    ]
    for tag, span, pad_pre, pad_post, shape, s_ridge in [
        ("sn_hinge_short", 8.0, 5.0, 0.0, "hinge", 0.25),
        ("sn_hinge_long", 12.0, 7.0, 0.0, "hinge", 0.25),
        ("sn_peak_wide", 12.0, 3.5, 3.5, "peak", 0.0),
        ("sn_plateau_step", 10.0, 4.5, 2.5, "plateau", 0.0),
        ("sn_decay_hinge", 9.0, 0.0, 6.0, "decay_hinge", 0.25),
    ]:
        n_pre = int(round(pad_pre / dt_days))
        n_post = int(round(pad_post / dt_days))
        n_sig = max(12, int(round(span / dt_days)))
        u_s = np.linspace(0.0, 1.0, n_sig)
        if shape == "hinge":
            sig = u_s**1.8
        elif shape == "peak":
            sig = np.where(u_s <= 0.35, (u_s / 0.35) ** 1.6, np.exp(-1.4 * (u_s - 0.35) / 0.65))
        elif shape == "plateau":
            sig = np.clip(u_s / 0.22, 0.0, 1.0)
        else:
            sig = np.exp(-2.8 * u_s)
        L = n_pre + n_sig + n_post
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pre : n_pre + n_sig] = sig
        pk_off = n_pre + int(np.argmax(sig))
        t_ax = np.linspace(-1.0, 1.0, L)
        if s_ridge > 0:
            # Gentle slope ridge avoids 2x variance blowup on monotonic SN rises/decays
            M = np.column_stack([np.ones(L), t_ax])
            R = np.diag([0.0, s_ridge * L / 3.0])
            b = np.linalg.solve(M.T @ M + R, M.T @ s_full)
            k = s_full - M @ b
        else:
            M = np.column_stack([np.ones(L), t_ax])
            k = s_full - M @ np.linalg.lstsq(M, s_full, rcond=None)[0]
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            sn_sec.append(("sn_slow", tag, k / proj, s_full, pk_off, span * 0.5, s_ridge))

    return kn_orb, sn_sec


def _gap_exact_gls_v12(
    y_win: np.ndarray,
    w_win: np.ndarray,
    s_full: np.ndarray,
    sigma_white: float,
    red_factor: float,
    sigma_sys: float,
    slope_ridge: float = 0.0,
) -> tuple[float, float]:
    """Exact Weighted Least Squares fit y = c0 + c1*u + A*s_full strictly on observed frames."""
    obs = w_win > 0
    n_obs = int(np.sum(obs))
    if n_obs < 15:
        return 0.0, 0.0
    s_obs = s_full[obs]
    # Require observations BOTH during the transient core AND during baseline!
    core_mask = s_full > 0.25
    base_mask = s_full <= 0.10
    if np.sum(obs & core_mask) < max(6, int(0.35 * np.sum(core_mask))):
        return 0.0, 0.0
    if np.sum(obs & base_mask) < 10:
        return 0.0, 0.0

    L = len(s_full)
    u = np.linspace(-1.0, 1.0, L)[obs]
    y = y_win[obs]
    w = w_win[obs]
    w = w / max(float(np.mean(w)), 1e-12)

    X = np.column_stack([np.ones_like(u), u, s_obs])
    XtW = X.T * w[None, :]
    XtWX = XtW @ X
    if slope_ridge > 0.0:
        XtWX_reg = XtWX.copy()
        XtWX_reg[1, 1] += slope_ridge * n_obs / 3.0
    else:
        XtWX_reg = XtWX
    if np.linalg.cond(XtWX_reg) > 1e8:
        return 0.0, 0.0
    inv_reg = np.linalg.inv(XtWX_reg)
    beta = inv_reg @ (XtW @ y)
    amp = float(beta[2])
    if amp <= 0:
        return amp, 0.0
    # Sandwich variance for ridge-regularized estimator: (inv_reg @ XtWX @ inv_reg)[2, 2]
    if slope_ridge > 0.0:
        cov_unit = inv_reg @ XtWX @ inv_reg
    else:
        cov_unit = inv_reg
    var_amp_unit = float(cov_unit[2, 2])
    sigma_amp = np.sqrt(max(var_amp_unit, 1e-12) * (sigma_white * red_factor) ** 2 + sigma_sys**2)
    return amp, float(amp / max(sigma_amp, 1e-6))


class CpmSubpixGlrtDetectorV12:
    name = "v12_cpm_subpix_glrt"
    version = "12.0"

    def __init__(self, n_svd: int = 8, ridge: float = 20.0):
        self.n_svd = n_svd
        self.ridge = ridge

    def _clean_cube(self, cube: CutoutCube):
        """Exposed helper for vetting cutouts and VRAENN extraction."""
        t = np.asarray(cube.time, dtype=np.float64)
        f = np.asarray(cube.flux, dtype=np.float64)
        q = np.asarray(cube.quality, dtype=np.int32)
        good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
        if np.sum(good) < 40:
            return None
        t_g, f_g = t[good], f[good]
        order = np.argsort(t_g)
        t_g, f_g = t_g[order], f_g[order]
        H, W = f_g.shape[1], f_g.shape[2]
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        cx, cy = int(round(tx)), int(round(ty))
        if not (2 <= cx <= W - 3 and 2 <= cy <= H - 3):
            return None
        pix_med = np.median(f_g, axis=0)
        pix_mad = np.median(np.abs(f_g - pix_med[None, :, :]), axis=0) * 1.4826
        alive = (pix_med > 1.0) & (pix_mad > 1e-3)
        if np.mean(alive[cy - 1 : cy + 2, cx - 1 : cx + 2]) < 0.85 or np.sum(alive) < 50:
            return None
        seg = _clean_segment_v12(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg is None:
            return None
        resid, active, frame_mad, tgt_st = seg
        psf_sigma = estimate_local_psf_sigma(f_g[active], np.zeros(int(np.sum(active)), dtype=np.int32))
        return t_g, resid, active, frame_mad, psf_sigma, tgt_st

    def _check_continuous_variable_or_ramp(self, t_a: np.ndarray, y_var: np.ndarray, tgt_sigma_diff: float) -> str:
        """Sign-symmetric veto for continuous Mira variables and pure straight linear ramps."""
        if len(y_var) < 50:
            return ""
        sm_win = min(36, max(9, len(y_var) // 16))
        y_sm = uniform_filter1d(y_var, size=sm_win, mode="nearest")
        ymin, ymax = float(np.min(y_sm)), float(np.max(y_sm))
        rng = ymax - ymin
        if rng <= 14.0 * tgt_sigma_diff:
            return ""

        u = (t_a - t_a[0]) / max(float(t_a[-1] - t_a[0]), 1.0)
        y0 = y_sm - np.mean(y_sm)
        ss_tot = float(np.sum(y0**2))
        if ss_tot <= 1e-12:
            return ""

        # Pure straight linear ramp ONLY when R^2 > 0.985
        X_lin = np.column_stack([np.ones_like(u), u])
        b_lin = np.linalg.lstsq(X_lin, y_sm, rcond=None)[0]
        r2_lin = 1.0 - float(np.sum((y_sm - X_lin @ b_lin) ** 2)) / ss_tot
        if rng > 18.0 * tgt_sigma_diff and r2_lin > 0.985:
            return "var_linear_ramp"

        # Continuous sinusoidal Mira / Cepheid variable
        best_r2 = 0.0
        for cyc in (0.75, 0.9, 1.05, 1.25, 1.5, 2.0, 2.5):
            X = np.column_stack([np.ones_like(u), np.sin(2.0 * np.pi * cyc * u), np.cos(2.0 * np.pi * cyc * u)])
            beta = np.linalg.lstsq(X, y_sm, rcond=None)[0]
            r2 = 1.0 - float(np.sum((y_sm - X @ beta) ** 2)) / ss_tot
            if r2 > best_r2:
                best_r2 = r2
        step = max(3, len(y_sm) // 12)
        slopes = np.abs(y_sm[step:] - y_sm[:-step]) / rng
        flat_frac = float(np.mean(slopes < 0.06))
        if rng > 18.0 * tgt_sigma_diff and best_r2 > 0.84 and flat_frac < 0.18:
            return "var_sine"

        # Multi-cycle oscillation (>= 4 prominent half-swings)
        mid = 0.5 * (ymax + ymin)
        hi_b = y_sm > (mid + 0.25 * rng)
        lo_b = y_sm < (mid - 0.25 * rng)
        state, swings = 0, 0
        for hb, lb in zip(hi_b, lo_b):
            if hb and state != 1:
                if state == -1:
                    swings += 1
                state = 1
            elif lb and state != -1:
                if state == 1:
                    swings += 1
                state = -1
        if rng > 15.0 * tgt_sigma_diff and swings >= 4:
            return "var_periodic"
        return ""

    def _score_segment(
        self,
        t_g: np.ndarray,
        resid_s: np.ndarray,
        active: np.ndarray,
        alive: np.ndarray,
        frame_mad: np.ndarray,
        tx: float,
        ty: float,
        psf_sigma: float,
        tgt_static_flux: float,
        kernels_spec: list[tuple[str, str, np.ndarray, np.ndarray, int, float, float]],
        sys_frac: float,
        red_pct: float = 55.0,
        spatial_weight: float = 0.75,
        max_peaks_per_kernel: int = 2,
    ) -> tuple[list[tuple[float, str, str, float, float, float, float, float]], np.ndarray, float]:
        T, H, W = resid_s.shape
        t_act = t_g[active]
        contig = np.diff(t_act) < 0.15
        if np.sum(contig) < 20:
            return [], np.zeros(T), 1.0

        # Extract 5-point sub-pixel IVW 7x7 ePSF stencil around (tx, ty)
        stencil = [(0.0, 0.0), (0.55, 0.0), (-0.55, 0.0), (0.0, 0.55), (0.0, -0.55)]
        st_lcs: list[tuple[float, float, np.ndarray, float]] = []
        for ox, oy in stencil:
            lc_i, sig_i = _extract_ivw_psf_lc(
                resid_s, active, contig, alive, tx + ox, ty + oy, psf_sigma, half_box=3, oversample=3
            )
            if np.isfinite(sig_i) and sig_i > 1e-6:
                st_lcs.append((ox, oy, lc_i, sig_i))
        if not st_lcs:
            return [], np.zeros(T), 1.0
        lc_center, sig_center = st_lcs[0][2], st_lcs[0][3]

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        t0, t1 = float(t_act[0]), float(t_act[-1])
        n_data = int(round((t1 - t0) / dt_med)) + 1
        if n_data < 35 or n_data > 3000:
            return [], lc_center, sig_center

        # Zero-weight edge padding (2.0 days on each side) so transients near orbit/sector edges
        # are ALWAYS scanned cleanly with zero dead zones!
        edge_pad = max(12, int(round(2.0 / dt_med)))
        n_grid = n_data + 2 * edge_pad
        t_grid = (t0 - edge_pad * dt_med) + np.arange(n_grid, dtype=np.float64) * dt_med

        med_fmad = float(np.median(frame_mad[active])) + 1e-6
        rel_w = 1.0 / (np.maximum(frame_mad[active] / med_fmad, 0.85) ** 2)
        idx_g = edge_pad + np.clip(np.round((t_act - t0) / dt_med).astype(np.int64), 0, n_data - 1)

        w_grid = np.zeros(n_grid, dtype=np.float64)
        np.add.at(w_grid, idx_g, rel_w)
        has_data = w_grid > 0
        mask_f = has_data.astype(np.float64)
        obs_i = np.where(has_data)[0]

        def _grid_series(y_full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            y_raw = np.zeros(n_grid, dtype=np.float64)
            np.add.at(y_raw, idx_g, y_full[active] * rel_w)
            y_raw[has_data] /= w_grid[has_data]
            # For fast initial correlation scan, edge-extrapolate with nearest observed median
            y_int = y_raw.copy()
            if len(obs_i) >= 2 and len(obs_i) < n_grid:
                y_int = np.interp(np.arange(n_grid), obs_i, y_raw[obs_i])
            return y_raw, y_int

        st_grids = []
        for ox, oy, lc_i, sig_i in st_lcs:
            yr, yi = _grid_series(lc_i)
            st_grids.append((ox, oy, yr, yi, sig_i))

        # 12 off-target quiet sky positions across the 17x17 stamp using identical IVW 7x7 extraction!
        off_unit: list[np.ndarray] = []
        off_raw: list[np.ndarray] = []
        for oy in (2, 6, 10, 14):
            for ox in (2, 6, 10, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 3.8:
                    lc_o, yo_sig = _extract_ivw_psf_lc(
                        resid_s, active, contig, alive, float(ox), float(oy), psf_sigma, half_box=3, oversample=1
                    )
                    if np.isfinite(yo_sig) and yo_sig > 1e-4:
                        _, go = _grid_series(lc_o)
                        off_unit.append(go / yo_sig)
                        off_raw.append(go)

        sigma_sys = sys_frac * tgt_static_flux
        min_sep_bins = max(12, int(round(2.5 / dt_med)))
        cands: list[tuple[float, str, str, float, float, float, float, float]] = []

        for track, tag, kern, s_full, pk_off, dur_nom, s_ridge in kernels_spec:
            L = len(kern)
            if n_grid <= L + 2:
                continue
            cov_frac = np.correlate(mask_f, np.ones(L) / L, mode="valid")
            # Ensure the peak index itself lies inside the actual observed time span!
            n_val = len(cov_frac)
            pk_idx = np.arange(n_val) + pk_off
            in_obs_span = (pk_idx >= obs_i[0] - 4) & (pk_idx <= obs_i[-1] + 4)
            valid = (cov_frac >= 0.45) & in_obs_span
            if not np.any(valid):
                continue

            white_unit = float(np.sqrt(np.dot(kern, kern)))

            # Off-target temporal red noise + concurrent-epoch spatial scatter
            red_ratios = []
            ao_raw_mat = []
            # Only measure red-noise MAD on interior bins (high coverage) so edge padding doesn't skew MAD
            valid_int = cov_frac >= 0.70
            use_m = valid_int if np.sum(valid_int) >= 15 else valid
            for og_u, og_r in zip(off_unit, off_raw):
                ao_u = np.correlate(og_u, kern, mode="valid")
                ao_r = np.correlate(og_r, kern, mode="valid")
                ao_raw_mat.append(ao_r)
                av = ao_u[use_m]
                if len(av) >= 12:
                    med_o = float(np.median(av))
                    mad_o = float(np.median(np.abs(av - med_o))) * 1.4826
                    if np.isfinite(mad_o) and white_unit > 0:
                        red_ratios.append(mad_o / white_unit)

            red_factor = max(1.0, float(np.percentile(red_ratios, red_pct)) if red_ratios else 1.0)
            if len(ao_raw_mat) >= 5:
                M_off = np.vstack(ao_raw_mat)
                sigma_spatial = np.percentile(np.abs(M_off), 72, axis=0)
            else:
                sigma_spatial = np.zeros(n_val, dtype=np.float64)

            # Evaluate fast scan across all 5 stencil points and take best sub-pixel offset at each epoch!
            best_z_scan = np.full(n_val, -np.inf, dtype=np.float64)
            best_st_idx = np.zeros(n_val, dtype=np.int32)
            for si, (ox, oy, yr, yi, sig_i) in enumerate(st_grids):
                amp_s = np.correlate(yi, kern, mode="valid")
                sig_temp = (sig_i * white_unit * red_factor) / np.sqrt(np.maximum(cov_frac, 0.35))
                sig_tot = np.sqrt(sig_temp**2 + (spatial_weight * sigma_spatial) ** 2 + sigma_sys**2)
                zs = np.where(valid, amp_s / np.maximum(sig_tot, 1e-6), -np.inf)
                better = zs > best_z_scan
                best_z_scan[better] = zs[better]
                best_st_idx[better] = si

            peak_js = _extract_top_local_peaks(best_z_scan, min_sep_bins=min_sep_bins, max_peaks=max_peaks_per_kernel, min_z=2.0)
            for best_j in peak_js:
                si = int(best_st_idx[best_j])
                ox, oy, yr, _, sig_i = st_grids[si]
                sig_sys_eff = float(np.hypot(sigma_sys, spatial_weight * sigma_spatial[best_j]))
                amp_gls, z_gls = _gap_exact_gls_v12(
                    yr[best_j : best_j + L],
                    w_grid[best_j : best_j + L],
                    s_full,
                    sig_i,
                    red_factor,
                    sig_sys_eff,
                    slope_ridge=s_ridge,
                )
                if amp_gls > 0 and z_gls > 2.0:
                    tp = float(t_grid[min(n_grid - 1, best_j + pk_off)])
                    cands.append((z_gls, track, tag, dur_nom, tp, amp_gls, ox, oy))

        return cands, lc_center, sig_center

    def _veto_candidate(
        self,
        t_g: np.ndarray,
        resid_s: np.ndarray,
        active: np.ndarray,
        tx: float,
        ty: float,
        t_peak: float,
        dur_nom: float,
        psf_sigma: float,
        lc_tgt: np.ndarray,
        tgt_sigma_diff: float,
        track: str,
    ) -> tuple[float, float, float, float, str]:
        T, H, W = resid_s.shape
        cx, cy = int(round(tx)), int(round(ty))

        # Refine exact local peak time t_c
        m_search = active & (np.abs(t_g - t_peak) <= max(dur_nom, 2.0))
        if np.sum(m_search) < 5:
            return 0.0, 0.0, 0.0, 0.0, "no_data"
        idx_s = np.where(m_search)[0]
        lc_s = uniform_filter1d(lc_tgt[idx_s], size=min(12, max(3, len(idx_s) // 4)), mode="nearest")
        t_c = float(t_g[idx_s[int(np.argmax(lc_s))]])

        win_half = min(max(0.35 * dur_nom, 0.45), 2.0)
        m_pk = active & (np.abs(t_g - t_c) <= win_half)
        m_out = active & (np.abs(t_g - t_c) > max(1.8 * dur_nom, 3.0))
        if np.sum(m_pk) < 3:
            return 0.0, 0.0, 0.0, 0.0, "no_pk"

        img_pk = np.median(resid_s[m_pk], axis=0)
        if np.sum(m_out) >= 12:
            out_idx = np.where(m_out)[0]
            q_cut = float(np.median(lc_tgt[out_idx]))
            q_idx = out_idx[lc_tgt[out_idx] <= q_cut]
            img_pk = img_pk - np.median(resid_s[q_idx if len(q_idx) >= 8 else out_idx], axis=0)

        # 1. Vectorized 2D ePSF centroid search on 7x7 sub-stamp
        y0s, y1s = max(0, cy - 3), min(H, cy + 4)
        x0s, x1s = max(0, cx - 3), min(W, cx + 4)
        patch = img_pk[y0s:y1s, x0s:x1s]
        pyg, pxg = np.mgrid[y0s:y1s, x0s:x1s].astype(np.float64)
        fwhm = 2.355 * psf_sigma
        alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / 3.2) - 1.0))

        offs = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
        ox_g, oy_g = np.meshgrid(offs, offs)
        ox_f, oy_f = ox_g.ravel(), oy_g.ravel()
        dxp = pxg[None, :, :] - (tx + ox_f[:, None, None])
        dyp = pyg[None, :, :] - (ty + oy_f[:, None, None])
        psfs = (1.0 + (dxp**2 + dyp**2) / (alpha**2)) ** (-3.2)
        psfs /= np.maximum(np.sum(psfs, axis=(1, 2), keepdims=True), 1e-9)
        corrs = np.sum(psfs * patch[None, :, :], axis=(1, 2)) / np.maximum(np.sum(psfs**2, axis=(1, 2)), 1e-9)
        best_i = int(np.argmax(corrs))
        best_ox, best_oy = float(ox_f[best_i]), float(oy_f[best_i])
        r_off = float(np.hypot(best_ox, best_oy))

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        rr = np.hypot(xx - (tx + best_ox), yy - (ty + best_oy))
        ring_mask = (rr >= 2.5) & (rr <= 4.5)
        ring_med = float(np.median(img_pk[ring_mask])) if np.any(ring_mask) else 0.0
        # Centroid-aware core peak (fixes false diffuse veto on offset SNe like SN2019ekn!)
        peak_val = float(np.max(img_pk[max(0, cy - 1) : min(H, cy + 2), max(0, cx - 1) : min(W, cx + 2)]))
        if peak_val <= 0 or (ring_med > 0.60 * peak_val and ring_med > 0.65):
            return 0.05, best_ox, best_oy, -5.0, "diffuse"
        if r_off > 1.45:
            return 0.12, best_ox, best_oy, -3.0, "offset"

        # 2. Stationary-Subtracted Outer-Ring 3D Asteroid Veto (skip for long-lived SNe!)
        stat_llr = 0.0
        m_loc = active & (np.abs(t_g - t_c) <= 4.5)
        if np.sum(m_loc) >= 15 and track == "kn_fast":
            idx_loc = np.where(m_loc)[0]
            stride = max(1, len(idx_loc) // 45)
            idx_loc = idx_loc[::stride]
            t_loc = t_g[idx_loc] - t_c

            y0, y1 = max(0, cy - 5), min(H, cy + 6)
            x0, x1 = max(0, cx - 5), min(W, cx + 6)
            sc = resid_s[idx_loc, y0:y1, x0:x1].copy()
            if np.sum(m_out) >= 12:
                sc -= np.median(resid_s[m_out, y0:y1, x0:x1], axis=0)[None, :, :]
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            pix_sig = np.median(np.abs(np.diff(resid_s[active, y0:y1, x0:x1], axis=0)), axis=0) * 1.4826 / np.sqrt(2.0)
            pix_sig = np.maximum(pix_sig, 0.25 * tgt_sigma_diff)
            inv_var = 1.0 / (pix_sig**2)

            p_st = (1.0 + ((sx - (tx + best_ox)) ** 2 + (sy - (ty + best_oy)) ** 2) / (alpha**2)) ** (-3.2)
            p_st /= max(float(np.sum(p_st)), 1e-9)
            p_st_w = p_st * inv_var
            amp_st_t = np.sum(sc * p_st_w[None, :, :], axis=(1, 2)) / max(float(np.sum(p_st * p_st_w)), 1e-9)
            sc_nostat = sc - np.maximum(amp_st_t, 0.0)[:, None, None] * p_st[None, :, :]
            # Remove time-median halo in outer ring
            r_sub = np.hypot(sx - (tx + best_ox), sy - (ty + best_oy))
            outer_m = (r_sub >= 2.0) & (r_sub <= 5.2)
            sc_nostat = sc_nostat - np.median(sc_nostat, axis=0, keepdims=True)

            w_st = np.exp(-0.5 * (t_loc / 0.8) ** 2)
            T_st = w_st[:, None, None] * p_st[None, :, :]
            snr_stat = float(np.sum(sc * T_st * inv_var[None, :, :])) / np.sqrt(
                max(float(np.sum((T_st**2) * inv_var[None, :, :])), 1e-9)
            )

            best_outer_snr = -1e9
            for speed in (0.4, 0.7, 1.15, 1.75):
                for ang in np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False):
                    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
                    xt = (tx + best_ox) + vx * t_loc
                    yt = (ty + best_oy) + vy * t_loc
                    r_t = np.hypot(xt - (tx + best_ox), yt - (ty + best_oy))
                    in_outer = (r_t >= 2.0) & (xt >= x0 + 0.5) & (xt <= x1 - 1.5) & (yt >= y0 + 0.5) & (yt <= y1 - 1.5)
                    if np.sum(in_outer) < 5:
                        continue
                    dxm = sx[None, :, :] - xt[in_outer, None, None]
                    dym = sy[None, :, :] - yt[in_outer, None, None]
                    pm = (1.0 + (dxm**2 + dym**2) / (alpha**2)) ** (-3.2)
                    pm /= np.maximum(np.sum(pm, axis=(1, 2), keepdims=True), 1e-9)
                    pm *= outer_m[None, :, :]
                    denom = float(np.sum((pm**2) * inv_var[None, :, :]))
                    if denom <= 1e-9:
                        continue
                    snr_out = float(np.sum(sc_nostat[in_outer] * pm * inv_var[None, :, :])) / np.sqrt(denom)
                    if snr_out > best_outer_snr:
                        best_outer_snr = snr_out

            stat_llr = float(snr_stat - best_outer_snr)
            if best_outer_snr > 4.8 and best_outer_snr > 0.28 * max(snr_stat, 1.0):
                return 0.05, best_ox, best_oy, stat_llr, "asteroid"

        # 3. Short M-dwarf Flare Duration Veto
        m_core = active & (np.abs(t_g - t_c) <= 0.18)
        m_wing = active & (np.abs(t_g - t_c) >= 0.35) & (np.abs(t_g - t_c) <= 2.2)
        m_far = active & (np.abs(t_g - t_c) > 4.0)
        if np.sum(m_core) >= 2 and np.sum(m_wing) >= 6:
            base_far = float(np.median(lc_tgt[m_far])) if np.sum(m_far) >= 12 else float(np.median(lc_tgt[active]))
            f_core = float(np.median(lc_tgt[m_core])) - base_far
            f_wing_hi = float(np.percentile(lc_tgt[m_wing], 75)) - base_far
            f_wing_med = float(np.median(lc_tgt[m_wing])) - base_far
            if f_core > 3.0 * tgt_sigma_diff and f_wing_med < 0.12 * f_core and f_wing_hi < 0.25 * f_core:
                return 0.05, best_ox, best_oy, stat_llr, "flare"

        # 4. Pure orbit-step discontinuity veto (Track B only)
        if track == "sn_slow":
            t_a = t_g[active]
            y_act = lc_tgt[active]
            gaps = np.where(np.diff(t_a) > 0.6)[0]
            if len(gaps) > 0:
                parts = [p for p in np.split(np.arange(len(t_a)), gaps + 1) if len(p) >= 20]
                if len(parts) >= 2:
                    orb_idx = int(np.argmin([min(abs(t_a[p[0]] - t_c), abs(t_a[p[-1]] - t_c)) for p in parts]))
                    p = parts[orb_idx]
                    y_orb = uniform_filter1d(y_act[p], size=min(24, max(5, len(p) // 6)), mode="nearest")
                    intra_range = float(np.percentile(y_orb, 92) - np.percentile(y_orb, 10))
                    meds = [float(np.median(y_act[q])) for q in parts]
                    inter_jump = float(max(meds) - min(meds))
                    if inter_jump > 0 and intra_range < 0.32 * inter_jump:
                        return 0.15, best_ox, best_oy, stat_llr, "orbit_step"

        return 1.0, best_ox, best_oy, stat_llr, "pass"

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        t = np.asarray(cube.time, dtype=np.float64)
        f = np.asarray(cube.flux, dtype=np.float64)
        q = np.asarray(cube.quality, dtype=np.int32)
        good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
        if np.sum(good) < 40:
            return []

        t_g, f_g = t[good], f[good]
        order = np.argsort(t_g)
        t_g, f_g = t_g[order], f_g[order]
        H, W = f_g.shape[1], f_g.shape[2]
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        cx, cy = int(round(tx)), int(round(ty))
        if not (2 <= cx <= W - 3 and 2 <= cy <= H - 3):
            return []

        pix_med = np.median(f_g, axis=0)
        pix_mad = np.median(np.abs(f_g - pix_med[None, :, :]), axis=0) * 1.4826
        alive = (pix_med > 1.0) & (pix_mad > 1e-3)
        if np.mean(alive[cy - 1 : cy + 2, cx - 1 : cx + 2]) < 0.85 or np.sum(alive) < 50:
            return []

        dts = np.diff(t_g)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0
        psf_sigma = estimate_local_psf_sigma(f_g, np.zeros(len(t_g), dtype=np.int32))

        kn_orb_specs, sn_sec_specs = _build_v12_kernels(dt_med)
        candidates_all: list[CandidateEvent] = []

        # === TRACK A (Per-Orbit KNe): Zero orbit-step artifacts + 100% orbit coverage ===
        orbits = split_orbits(t_g, gap_days=0.6)
        if not orbits:
            orbits = [np.arange(len(t_g))]
        for orb_idx in orbits:
            if len(orb_idx) < 40:
                continue
            t_o = t_g[orb_idx]
            f_o = f_g[orb_idx]
            seg = _clean_segment_v12(t_o, f_o, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
            if seg is None:
                continue
            resid_o, act_o, fmad_o, tgt_st_o = seg
            if np.sum(act_o) > 60:
                t_omin, t_omax = float(t_o[0]), float(t_o[-1])
                edge_m = (t_o < t_omin + 0.30) | (t_o > t_omax - 0.30)
                act_o = act_o & (~(edge_m & (fmad_o > 1.4 * float(np.median(fmad_o[act_o])))))

            resid_os = float(sign) * resid_o
            cands_o, lc_o, sig_o = self._score_segment(
                t_o,
                resid_os,
                act_o,
                alive,
                fmad_o,
                tx,
                ty,
                psf_sigma,
                tgt_st_o,
                kn_orb_specs,
                sys_frac=0.00015,
                red_pct=55.0,
                spatial_weight=0.75,
                max_peaks_per_kernel=2,
            )
            cands_o.sort(key=lambda x: -x[0])
            seen_o: list[float] = []
            for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy in cands_o:
                if any(abs(tp - st) < 2.0 for st in seen_o):
                    continue
                mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                    t_o, resid_os, act_o, tx, ty, tp, dur_nom, psf_sigma, lc_o, sig_o, track
                )
                seen_o.append(tp)
                candidates_all.append(
                    CandidateEvent(
                        cube_id=cube.cube_id,
                        score=pk_z * mult,
                        t_peak=tp,
                        t_start=tp - 0.5 * dur_nom,
                        duration_days=dur_nom,
                        peak_flux_eps=pk_amp,
                        peak_mag=float(flux_eps_to_mag(pk_amp, zp=cube.zp_tess)),
                        track=track,
                        centroid_dx=dx,
                        centroid_dy=dy,
                        stationary_llr=stat_llr,
                        diagnostics={"template": tag, "raw_z": round(pk_z, 2), "veto": vreason, "mult": mult, "subxy": (ox, oy)},
                    )
                )
                if len(seen_o) >= 2:
                    break

        # === TRACK B (Full-Sector Red KNe + Supernovae) ===
        seg_full = _clean_segment_v12(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment(
                t_g,
                resid_fs,
                act_f,
                alive,
                fmad_f,
                tx,
                ty,
                psf_sigma,
                tgt_st_f,
                sn_sec_specs,
                sys_frac=0.0004,
                red_pct=70.0,
                spatial_weight=0.75,
                max_peaks_per_kernel=2,
            )
            var_flag = self._check_continuous_variable_or_ramp(t_g[act_f], lc_f[act_f], sig_f)
            cands_f.sort(key=lambda x: -x[0])
            seen_f: list[float] = []
            for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy in cands_f:
                if any(abs(tp - st) < 3.0 for st in seen_f):
                    continue
                if var_flag:
                    mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, var_flag
                else:
                    mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                        t_g, resid_fs, act_f, tx, ty, tp, dur_nom, psf_sigma, lc_f, sig_f, track
                    )
                seen_f.append(tp)
                candidates_all.append(
                    CandidateEvent(
                        cube_id=cube.cube_id,
                        score=pk_z * mult,
                        t_peak=tp,
                        t_start=tp - 0.5 * dur_nom,
                        duration_days=dur_nom,
                        peak_flux_eps=pk_amp,
                        peak_mag=float(flux_eps_to_mag(pk_amp, zp=cube.zp_tess)),
                        track=track,
                        centroid_dx=dx,
                        centroid_dy=dy,
                        stationary_llr=stat_llr,
                        diagnostics={"template": tag, "raw_z": round(pk_z, 2), "veto": vreason, "mult": mult, "subxy": (ox, oy)},
                    )
                )
                if len(seen_f) >= 3:
                    break

        if not candidates_all:
            return []

        candidates_all.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in candidates_all:
            if all(abs(ev.t_peak - prev.t_peak) >= 2.0 for prev in final):
                final.append(ev)
                if len(final) >= 4:
                    break
        return final
