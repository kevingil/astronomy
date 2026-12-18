"""v4_glrt_whitened: Exact correlated-noise GLRT matched filter with:
  1. Multiplicative + gradient spacecraft jitter subtraction ([dI/dx, dI/dy, lap(I), I, x*I, y*I])
  2. High-pass Differential Co-Trending (PLD) + sky-strap coupling (zero SN/KN self-subtraction)
  3. Exact Bartlett / lag-covariance variance for every matched filter template + bright-star systematic floor
  4. Orbit-gap step-jump rejection (requires genuine intra-orbit rise/decay, not pure downlink discontinuity)
  5. Flanking-baseline KN filter bank + piecewise continuous SN filter bank
  6. 2D ePSF monopole centroid check + Outer-ring 3D moving-asteroid veto + short-flare veto.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube


def _build_flanking_kn_kernels(dt_days: float) -> list[tuple[str, np.ndarray, int, float]]:
    """Build zero-mean flanking-baseline matched-filter kernels for KNe & fast transients.

    Each kernel has: [pre-baseline (-B), transient pulse (+P), post-baseline (-B)],
    constructed so sum(k) == 0 AND sum(t * k) == 0 (orthogonal to BOTH constant offset
    AND linear drift!!).
    Returns list of (tag, kernel, pk_offset_in_kernel, nominal_duration_days).
    """
    out = []
    for tag, t_rise, t_decay, span, pad in [
        ("kn_fast", 0.20, 1.3, 4.0, 2.5),
        ("kn_mid", 0.40, 2.8, 7.5, 3.0),
        ("kn_red", 0.85, 5.2, 11.0, 3.5),
    ]:
        n_pad = max(6, int(round(pad / dt_days)))
        n_sig = max(9, int(round(span / dt_days)))
        tau = np.arange(n_sig, dtype=np.float64) * dt_days
        sig = (1.0 - np.exp(-tau / t_rise)) * np.exp(-tau / t_decay)
        sig /= max(float(np.max(sig)), 1e-9)

        # Full support: [pre-pad, sig, post-pad]
        L = 2 * n_pad + n_sig
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pad : n_pad + n_sig] = sig
        pk_off = n_pad + int(np.argmax(sig))

        # Project s_full orthogonal to [1, t] so kernel is EXACTLY invariant to constant AND linear drift!
        u = np.linspace(-1.0, 1.0, L)
        M = np.column_stack([np.ones(L), u])
        coef = np.linalg.lstsq(M, s_full, rcond=None)[0]
        k = s_full - M @ coef
        # Normalize so inner product with unit-amplitude signal s_full equals 1.0!
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            k = k / proj
            out.append((tag, k, pk_off, t_decay))
    return out


def _build_sn_kernels(dt_days: float) -> list[tuple[str, np.ndarray, int, float]]:
    """Build zero-mean local-baseline templates for SNe (rise, plateau, early decay).

    Uses pre-explosion or flanking baseline orthogonal to constant offset (NOT linear drift,
    so rising SNe keep 100% of their signal!).
    """
    out = []
    for tag, span, pad_pre, pad_post, shape in [
        ("sn_rise_short", 8.0, 4.0, 0.0, "rise"),
        ("sn_rise_long", 13.0, 5.0, 0.0, "rise"),
        ("sn_plateau", 9.0, 4.0, 2.0, "plateau"),
        ("sn_decay_early", 9.0, 0.0, 5.0, "decay"),
    ]:
        n_pre = int(round(pad_pre / dt_days))
        n_post = int(round(pad_post / dt_days))
        n_sig = max(12, int(round(span / dt_days)))
        u = np.linspace(0.0, 1.0, n_sig)
        if shape == "rise":
            sig = u**1.5
        elif shape == "plateau":
            sig = np.clip(u / 0.25, 0.0, 1.0)
        else:
            sig = np.exp(-2.0 * u)

        L = n_pre + n_sig + n_post
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pre : n_pre + n_sig] = sig
        pk_off = n_pre + int(np.argmax(sig))

        # Subtract mean so kernel is zero-sum (exact baseline contrast!)
        k = s_full - np.mean(s_full)
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            k = k / proj
            out.append((tag, k, pk_off, span * 0.55))
    return out


def _estimate_autocovariance(
    series_list: list[np.ndarray],
    active: np.ndarray,
    max_lag: int = 48,
) -> np.ndarray:
    """Estimate median normalized autocorrelation rho(lag) for lags 0..max_lag from off-target sky LCs."""
    rhos = []
    for y in series_list:
        ya = y[active]
        if len(ya) < max_lag + 20:
            continue
        # Clip extreme 5-sigma outliers before ACF estimation
        med = float(np.median(ya))
        mad = float(np.median(np.abs(ya - med))) * 1.4826 + 1e-6
        yc = np.clip(ya - med, -5.0 * mad, 5.0 * mad)
        var0 = float(np.mean(yc**2))
        if var0 <= 1e-12:
            continue
        r = np.zeros(max_lag + 1, dtype=np.float64)
        r[0] = 1.0
        for lag in range(1, max_lag + 1):
            r[lag] = float(np.mean(yc[:-lag] * yc[lag:])) / var0
        rhos.append(r)
    if not rhos:
        r = np.zeros(max_lag + 1, dtype=np.float64)
        r[0] = 1.0
        return r
    # Take 75th percentile of positive autocorrelation (conservative against red noise!) with Bartlett taper
    rho = np.percentile(np.vstack(rhos), 75, axis=0)
    rho[0] = 1.0
    # Enforce non-negative decaying envelope with Bartlett window so variance is strictly positive definite
    taper = 1.0 - np.arange(max_lag + 1, dtype=np.float64) / (max_lag + 1.0)
    rho = np.maximum(rho, 0.0) * taper
    return rho


def _bartlett_filter_variance(kernel: np.ndarray, rho: np.ndarray, sigma_white: float) -> float:
    """Exact variance of linear filter sum_t k_t y_t under stationary autocovariance sigma^2 * rho(lag)."""
    # Var = sigma^2 * (sum k_t^2 + 2 * sum_{lag=1..M} rho[lag] * sum_t k_t k_{t+lag})
    k2 = float(np.dot(kernel, kernel))
    L = len(kernel)
    max_lag = min(len(rho) - 1, L - 1)
    corr_sum = 0.0
    for lag in range(1, max_lag + 1):
        if rho[lag] > 0:
            corr_sum += rho[lag] * float(np.dot(kernel[:-lag], kernel[lag:]))
    var_unit = max(k2 + 2.0 * corr_sum, k2)  # strictly >= white-noise variance!
    return (sigma_white**2) * var_unit


class GlrtWhitenedDetectorV4:
    name = "v4_glrt_whitened"
    version = "4.0"

    def __init__(self, n_svd: int = 8, ridge: float = 20.0, frac_sys_floor: float = 0.004):
        self.n_svd = n_svd
        self.ridge = ridge
        self.frac_sys_floor = frac_sys_floor

    def _clean_cube(
        self, cube: CutoutCube
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
        t = np.asarray(cube.time, dtype=np.float64)
        f = np.asarray(cube.flux, dtype=np.float64)
        q = np.asarray(cube.quality, dtype=np.int32)

        good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
        if np.sum(good) < 40:
            return None

        t_g = t[good]
        f_g = f[good]
        order = np.argsort(t_g)
        t_g, f_g = t_g[order], f_g[order]
        T, H, W = f_g.shape

        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        cx, cy = int(round(tx)), int(round(ty))
        if not (2 <= cx <= W - 3 and 2 <= cy <= H - 3):
            return None

        # 1. Dead / zero-padded pixel mask
        pix_med = np.median(f_g, axis=0)
        pix_mad = np.median(np.abs(f_g - pix_med[None, :, :]), axis=0) * 1.4826
        alive = (pix_med > 1.0) & (pix_mad > 1e-3)
        if np.mean(alive[cy - 1 : cy + 2, cx - 1 : cx + 2]) < 0.85 or np.sum(alive) < 50:
            return None

        # 2. Global Earthshine / high-sky gating
        raw_sky = np.median(f_g[:, alive], axis=1)
        sky_med = float(np.median(raw_sky))
        sky_mad = float(np.median(np.abs(raw_sky - sky_med))) * 1.4826
        glint_sky = (raw_sky - sky_med) > max(5.0 * sky_mad, 30.0)
        quiet_frames = ~glint_sky
        if np.sum(quiet_frames) < 35:
            quiet_frames = raw_sky <= np.percentile(raw_sky, 60)

        f_rel = f_g - raw_sky[:, None, None]
        static_img = np.median(f_rel[quiet_frames], axis=0)
        diff0 = f_rel - static_img[None, :, :]

        # Record local static brightness at target (critical for bright-star systematic floor!)
        tgt_static_flux = float(max(0.0, np.max(static_img[cy - 1 : cy + 2, cx - 1 : cx + 2])))

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        dist_target = np.hypot(xx - tx, yy - ty)

        # 3. 2D quadratic sky + column straps + FULL jitter/throughput basis:
        # [dI/dx, dI/dy, laplacian(I), I_static, x*I_static, y*I_static]
        s_clean = np.where(alive, static_img, 0.0)
        gy, gx = np.gradient(s_clean)
        lap = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
        xn = (xx - W / 2.0) / (W / 2.0)
        yn = (yy - H / 2.0) / (H / 2.0)

        def _norm_img(im: np.ndarray) -> np.ndarray:
            sc = float(np.percentile(np.abs(im[alive]), 92))
            return im / max(sc, 1.0)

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

        for col in range(W):
            cm = bg_mask[:, col]
            if np.sum(cm) >= 3:
                diff1[:, :, col] -= np.median(diff1[:, cm, col], axis=1)[:, None]

        # Fit 6-mode image-gradient + multiplicative throughput basis on off-target alive pixels!
        off_alive = alive & (dist_target > 3.2)
        J_all = np.stack(
            [
                _norm_img(gx),
                _norm_img(gy),
                _norm_img(lap),
                _norm_img(s_clean),
                _norm_img(s_clean * xn),
                _norm_img(s_clean * yn),
            ],
            axis=-1,
        )
        J_off = J_all[off_alive]
        j_pinv = np.linalg.solve(J_off.T @ J_off + np.eye(6) * 2.0, J_off.T)
        c_jit = diff1[:, off_alive] @ j_pinv.T
        diff1 = diff1 - np.einsum("tk,hwk->thw", c_jit, J_all)

        # Per-frame spatial scatter gating
        bg_resid = diff1[:, bg_mask]
        frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
        med_fmad = float(np.median(frame_mad[quiet_frames]))
        bad_frame = glint_sky | (frame_mad > max(3.2 * med_fmad, 4.5))
        active = ~bad_frame
        if np.sum(active) < 35:
            active = frame_mad <= np.percentile(frame_mad, 70)

        # 4. High-Pass Differential Co-Trending (PLD) + Sky Coupling
        X_raw = diff1[:, off_alive]
        p_scale = np.median(np.abs(X_raw[active]), axis=0) * 1.4826
        v_off = p_scale > 1e-4
        X_std = np.zeros_like(X_raw)
        X_std[:, v_off] = np.clip(X_raw[:, v_off] / p_scale[v_off], -6.0, 6.0)

        Xa = X_std[active]
        n_comp = min(self.n_svd, Xa.shape[1] - 1, Xa.shape[0] // 4)
        if n_comp >= 2:
            cov = Xa.T @ Xa
            _, eigvecs = np.linalg.eigh(cov)
            top_v = eigvecs[:, -n_comp:][:, ::-1]
            B_raw = X_std @ top_v
            sky_std = np.clip((raw_sky - sky_med) / max(sky_mad, 1.0), -10.0, 10.0)
            B_raw = np.column_stack([B_raw, sky_std])
            b_s = np.sqrt(np.mean(B_raw[active] ** 2, axis=0)) + 1e-8
            B_raw = B_raw / b_s[None, :]

            dts = np.diff(t_g[active])
            dts = dts[(dts > 0) & (dts < 0.2)]
            dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0
            hp_win = max(7, int(round(1.0 / dt_med)))

            Y_flat = diff1.reshape(T, H * W)
            Ba = B_raw[active]
            Ya = Y_flat[active]
            H_B = Ba - uniform_filter1d(Ba, size=hp_win, axis=0, mode="nearest")
            H_Y = Ya - uniform_filter1d(Ya, size=hp_win, axis=0, mode="nearest")
            contig = np.diff(t_g[active]) < 0.15
            B_fit = np.vstack([H_B, np.diff(Ba, axis=0)[contig]])
            Y_fit = np.vstack([H_Y, np.diff(Ya, axis=0)[contig]])

            reg = np.eye(B_fit.shape[1]) * self.ridge
            beta = np.linalg.solve(B_fit.T @ B_fit + reg, B_fit.T @ Y_fit)
            resid_flat = Y_flat - B_raw @ beta
            resid_flat -= np.median(resid_flat[active], axis=0, keepdims=True)
            resid = resid_flat.reshape(T, H, W)
        else:
            resid = diff1

        resid[:, ~alive] = 0.0
        psf_sigma = estimate_local_psf_sigma(f_g[active], np.zeros(int(np.sum(active)), dtype=np.int32))
        return t_g, resid, active, frame_mad, psf_sigma, tgt_static_flux

    def _orbit_step_veto(self, t_g: np.ndarray, lc: np.ndarray, active: np.ndarray, t_peak: float, dur_nom: float) -> float:
        """Penalize pure orbit-gap step discontinuities that show no genuine intra-orbit evolution."""
        t_a = t_g[active]
        y_a = lc[active]
        gaps = np.where(np.diff(t_a) > 0.6)[0]
        if len(gaps) == 0:
            return 1.0
        # Split into orbits and check if peak is driven purely by a flat step across an orbit boundary
        parts = np.split(np.arange(len(t_a)), gaps + 1)
        parts = [p for p in parts if len(p) >= 20]
        if len(parts) < 2:
            return 1.0
        # Find orbit containing t_peak
        orb_idx = int(np.argmin([min(abs(t_a[p[0]] - t_peak), abs(t_a[p[-1]] - t_peak)) for p in parts]))
        p = parts[orb_idx]
        # Inside this orbit, measure peak-to-quiet intra-orbit contrast (90th - 15th percentile of 1d-smoothed LC)
        y_orb = uniform_filter1d(y_a[p], size=min(24, max(5, len(p) // 6)), mode="nearest")
        intra_range = float(np.percentile(y_orb, 92) - np.percentile(y_orb, 10))
        # Compare against inter-orbit median jump
        meds = [float(np.median(y_a[q])) for q in parts]
        inter_jump = float(max(meds) - min(meds))
        # If the inter-orbit jump is > 2.5x larger than any evolution INSIDE the peak orbit -> pure orbit step!
        if inter_jump > 0 and intra_range < 0.35 * inter_jump and dur_nom >= 4.0:
            return 0.15
        return 1.0

    def _spatial_and_kinematic_veto(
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
    ) -> tuple[float, float, float, float]:
        """2D monopole ePSF check, outer-ring 3D asteroid veto, short-flare veto, orbit-step veto."""
        T, H, W = resid_s.shape
        cx, cy = int(round(tx)), int(round(ty))

        m_search = active & (np.abs(t_g - t_peak) <= max(dur_nom, 2.0))
        if np.sum(m_search) < 5:
            return 0.0, 0.0, 0.0, 0.0
        idx_s = np.where(m_search)[0]
        lc_s = uniform_filter1d(lc_tgt[idx_s], size=min(12, max(3, len(idx_s) // 4)), mode="nearest")
        t_c = float(t_g[idx_s[int(np.argmax(lc_s))]])

        win_half = min(max(0.35 * dur_nom, 0.45), 2.0)
        m_pk = active & (np.abs(t_g - t_c) <= win_half)
        m_bg = active & (np.abs(t_g - t_c) > max(2.0 * dur_nom, 4.0))
        if np.sum(m_pk) < 3:
            return 0.0, 0.0, 0.0, 0.0

        img_pk = np.median(resid_s[m_pk], axis=0)
        if np.sum(m_bg) >= 15:
            img_pk = img_pk - np.median(resid_s[m_bg], axis=0)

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
        ring_mask = (rr >= 2.3) & (rr <= 4.2)
        ring_med = float(np.median(img_pk[ring_mask])) if np.any(ring_mask) else 0.0
        peak_pix_val = float(img_pk[cy, cx])
        if peak_pix_val <= 0 or (ring_med > 0.45 * peak_pix_val and ring_med > 0.35):
            return 0.05, best_ox, best_oy, -5.0
        if r_off > 1.35:
            return 0.12, best_ox, best_oy, -3.0

        # 2. Outer-Ring 3D Moving-Asteroid Veto (fast vectorized 4x12 grid on ~45 frames)
        m_loc = active & (np.abs(t_g - t_c) <= 4.5)
        stat_llr = 0.0
        if np.sum(m_loc) >= 15:
            idx_loc = np.where(m_loc)[0]
            stride = max(1, len(idx_loc) // 45)
            idx_loc = idx_loc[::stride]
            t_loc = t_g[idx_loc] - t_c

            y0, y1 = max(0, cy - 5), min(H, cy + 6)
            x0, x1 = max(0, cx - 5), min(W, cx + 6)
            sc = resid_s[idx_loc, y0:y1, x0:x1]
            if np.sum(m_bg) >= 15:
                sc = sc - np.median(resid_s[m_bg, y0:y1, x0:x1], axis=0)[None, :, :]
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            pix_sig = np.median(np.abs(np.diff(resid_s[active, y0:y1, x0:x1], axis=0)), axis=0) * 1.4826 / np.sqrt(2.0)
            pix_sig = np.maximum(pix_sig, 0.3 * tgt_sigma_diff)
            inv_var = 1.0 / (pix_sig**2)

            r_sub = np.hypot(sx - (tx + best_ox), sy - (ty + best_oy))
            outer_m = (r_sub >= 1.7) & (r_sub <= 5.2)

            w_st = np.exp(-0.5 * (t_loc / 0.8) ** 2)
            p_st = (1.0 + ((sx - (tx + best_ox)) ** 2 + (sy - (ty + best_oy)) ** 2) / (alpha**2)) ** (-3.2)
            p_st /= max(float(np.sum(p_st)), 1e-9)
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
                    in_outer = (r_t >= 1.7) & (xt >= x0 + 0.5) & (xt <= x1 - 1.5) & (yt >= y0 + 0.5) & (yt <= y1 - 1.5)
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
                    snr_out = float(np.sum(sc[in_outer] * pm * inv_var[None, :, :])) / np.sqrt(denom)
                    if snr_out > best_outer_snr:
                        best_outer_snr = snr_out

            stat_llr = float(snr_stat - best_outer_snr)
            if best_outer_snr > 5.0 and best_outer_snr > 0.32 * max(snr_stat, 1.0):
                return 0.05, best_ox, best_oy, stat_llr

        # 3. Short M-dwarf Flare Duration Veto
        m_core = active & (np.abs(t_g - t_c) <= 0.18)
        m_wing = active & (np.abs(t_g - t_c) >= 0.35) & (np.abs(t_g - t_c) <= 2.2)
        m_far = active & (np.abs(t_g - t_c) > 5.0)
        if np.sum(m_core) >= 2 and np.sum(m_wing) >= 6:
            base_far = float(np.median(lc_tgt[m_far])) if np.sum(m_far) >= 15 else float(np.median(lc_tgt[active]))
            f_core = float(np.median(lc_tgt[m_core])) - base_far
            f_wing_hi = float(np.percentile(lc_tgt[m_wing], 75)) - base_far
            f_wing_med = float(np.median(lc_tgt[m_wing])) - base_far
            if f_core > 3.0 * tgt_sigma_diff and f_wing_med < 0.12 * f_core and f_wing_hi < 0.25 * f_core:
                return 0.05, best_ox, best_oy, stat_llr

        # 4. Pure orbit-step discontinuity veto
        orb_mult = self._orbit_step_veto(t_g, lc_tgt, active, t_c, dur_nom)
        return orb_mult, best_ox, best_oy, stat_llr

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        cleaned = self._clean_cube(cube)
        if cleaned is None:
            return []
        t_g, resid, active, frame_mad, psf_sigma, tgt_static_flux = cleaned
        T, H, W = resid.shape
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        resid_s = float(sign) * resid

        psf = make_tess_epsf((H, W), tx, ty, sigma=psf_sigma, oversample=3)
        psf_norm = float(np.sum(psf**2))
        lc_tgt = np.einsum("thw,hw->t", resid_s, psf) / max(psf_norm, 1e-9)

        t_act = t_g[active]
        y_act = lc_tgt[active]
        contig = np.diff(t_act) < 0.15
        if np.sum(contig) < 25:
            return []
        tgt_sigma_diff = float(np.median(np.abs(np.diff(y_act)[contig]))) * 1.4826 / np.sqrt(2.0)
        if not np.isfinite(tgt_sigma_diff) or tgt_sigma_diff <= 1e-6:
            return []

        # Extract off-target quiet sky LCs to measure exact empirical autocorrelation rho(lag)
        off_series = []
        for oy in (2, 8, 14):
            for ox in (2, 8, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 4.0:
                    p_o = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    lc_o = np.einsum("thw,hw->t", resid_s, p_o) / max(float(np.sum(p_o**2)), 1e-9)
                    off_series.append(lc_o)

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        # Resample active frames onto uniform dt_med grid with zero-filled gaps (exact for linear convolution!)
        t0 = float(t_act[0])
        t1 = float(t_act[-1])
        n_grid = int(round((t1 - t0) / dt_med)) + 1
        if n_grid < 40 or n_grid > 4000:
            return []
        t_grid = t0 + np.arange(n_grid, dtype=np.float64) * dt_med
        y_grid = np.zeros(n_grid, dtype=np.float64)
        w_grid = np.zeros(n_grid, dtype=np.float64)

        med_fmad = float(np.median(frame_mad[active])) + 1e-6
        rel_w = 1.0 / (np.maximum(frame_mad[active] / med_fmad, 0.85) ** 2)
        idx_g = np.clip(np.round((t_act - t0) / dt_med).astype(np.int64), 0, n_grid - 1)
        np.add.at(y_grid, idx_g, y_act * rel_w)
        np.add.at(w_grid, idx_g, rel_w)
        has_data = w_grid > 0
        y_grid[has_data] /= w_grid[has_data]

        # Estimate empirical autocorrelation rho(lag) up to 2 days (96 bins) from off-target sky
        max_lag = min(96, n_grid // 6)
        rho = _estimate_autocovariance(off_series, active, max_lag=max_lag)

        # Bright-star systematic floor in e-/s (correlated across days on bright static stars!)
        sigma_sys_bright = self.frac_sys_floor * tgt_static_flux

        kn_kernels = _build_flanking_kn_kernels(dt_med)
        sn_kernels = _build_sn_kernels(dt_med)
        all_kernels = [("kn_fast", *x) for x in kn_kernels] + [("sn_slow", *x) for x in sn_kernels]

        raw_cands: list[tuple[float, str, str, float, float, float]] = []
        mask_f = has_data.astype(np.float64)

        for track, tag, kern, pk_off, dur_nom in all_kernels:
            L = len(kern)
            if n_grid <= L + 4:
                continue
            # Ensure >= 60% of the kernel window has active observations
            cov_frac = np.correlate(mask_f, np.ones(L) / L, mode="valid")
            # Zero-sum kernel applied to y_grid (masked by mask_f)
            # Local amplitude estimate adjusted for missing-data gaps
            amp_raw = np.correlate(y_grid * mask_f, kern, mode="valid")
            amp = amp_raw / np.maximum(cov_frac, 0.2)

            # Exact Bartlett correlated-noise variance for THIS kernel + bright-star systematic floor!
            var_corr = _bartlett_filter_variance(kern, rho, tgt_sigma_diff) / np.maximum(cov_frac, 0.3)
            # Slow SN templates suffer more from bright-star orbit/thermal drift than flanking KN templates!
            sys_mult = 1.0 if track == "kn_fast" else 2.5
            sigma_tot = np.sqrt(var_corr + (sys_mult * sigma_sys_bright) ** 2)

            z = np.where(cov_frac >= 0.60, amp / np.maximum(sigma_tot, 1e-6), -np.inf)
            best_j = int(np.argmax(z))
            pk_z = float(z[best_j])
            pk_amp = float(amp[best_j])
            if not np.isfinite(pk_z) or pk_amp <= 0 or pk_z <= 1.8:
                continue
            tp = float(t_grid[min(n_grid - 1, best_j + pk_off)])
            raw_cands.append((pk_z, track, tag, dur_nom, tp, pk_amp))

        if not raw_cands:
            return []

        raw_cands.sort(key=lambda x: -x[0])
        best_ev: CandidateEvent | None = None
        seen_t: list[float] = []
        veto_evals = 0
        for pk_z, track, tag, dur_nom, tp, pk_amp in raw_cands:
            if veto_evals >= 2 and any(abs(tp - st) < 1.5 for st in seen_t):
                continue
            mult, dx, dy, stat_llr = self._spatial_and_kinematic_veto(
                t_g, resid_s, active, tx, ty, tp, dur_nom, psf_sigma, lc_tgt, tgt_sigma_diff
            )
            seen_t.append(tp)
            veto_evals += 1
            final_score = pk_z * mult
            ev = CandidateEvent(
                cube_id=cube.cube_id,
                score=final_score,
                t_peak=tp,
                t_start=tp - 0.5 * dur_nom,
                duration_days=dur_nom,
                peak_flux_eps=pk_amp,
                peak_mag=float(flux_eps_to_mag(pk_amp, zp=cube.zp_tess)),
                track=track,
                centroid_dx=dx,
                centroid_dy=dy,
                stationary_llr=stat_llr,
                diagnostics={
                    "template": tag,
                    "raw_z": round(pk_z, 2),
                    "veto_mult": round(mult, 2),
                    "tgt_static": round(tgt_static_flux, 1),
                },
            )
            if best_ev is None or ev.score > best_ev.score:
                best_ev = ev
            if veto_evals >= 3:
                break

        return [best_ev] if best_ev is not None else []
