"""v2_whitened_3d: Image-gradient jitter subtraction (dI/dx, dI/dy, laplacian),
dead-pixel & Earthshine gating, fast off-target eigendecomposition PLD, physical
inverse-variance weighting with >=1.0 red-noise floor, 2D spatial ePSF confirmation,
moving-asteroid 3D veto, and short-flare duration veto.
"""

from __future__ import annotations

import numpy as np

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube


def _build_templates(dt_days: float) -> list[tuple[str, np.ndarray, float]]:
    """Build normalized KN (fast) and SN (slow/rising) matched-filter templates."""
    templates: list[tuple[str, np.ndarray, float]] = []

    # Track A: Kilonova / FBOT templates (rise 0.2-1.0d, fade 1.5-8d)
    for tag, t_rise, t_decay, span in [
        ("kn_fast", 0.25, 1.5, 5.0),
        ("kn_mid", 0.45, 3.2, 9.0),
        ("kn_red", 0.90, 6.0, 14.0),
    ]:
        n = max(9, int(round(span / dt_days)))
        tau = np.arange(n, dtype=np.float64) * dt_days
        k = (1.0 - np.exp(-tau / t_rise)) * np.exp(-tau / t_decay)
        k -= np.min(k)
        s = float(np.max(k))
        if s > 0:
            k /= s
        templates.append((tag, k, t_decay))

    # Track B: Supernova rising/plateau templates
    for tag, span, power in [
        ("sn_rise_short", 8.0, 1.5),
        ("sn_rise_long", 15.0, 1.8),
        ("sn_plateau", 10.0, 0.35),
    ]:
        n = max(13, int(round(span / dt_days)))
        u = np.linspace(0.0, 1.0, n)
        k = u**power
        templates.append((tag, k, span * 0.6))

    return templates


def _correlate_gls(
    y: np.ndarray,
    w: np.ndarray,
    kernel: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted GLS matched filter with complement-window quiet baseline estimation.

    Assumes w = 1 / sigma_t^2 in true inverse-variance (e-/s)^-2 units so snr is
    calibrated in physical white-noise sigma units.
    """
    T = len(y)
    L = len(kernel)
    if T <= L + 6:
        return np.zeros(T), np.zeros(T)

    wy = w * y
    n_valid = T - L + 1
    num_sig = np.correlate(wy, kernel, mode="valid")
    den_k1 = np.correlate(w, kernel, mode="valid")
    den_k2 = np.correlate(w, kernel**2, mode="valid")

    ones = np.ones(L, dtype=np.float64)
    tot_wy = float(np.sum(wy))
    tot_w = float(np.sum(w))
    in_wy = np.correlate(wy, ones, mode="valid")
    in_w = np.correlate(w, ones, mode="valid")
    out_w = np.maximum(tot_w - in_w, 1e-12)
    base = (tot_wy - in_wy) / out_w

    # Require sufficient active weight inside template window (avoid edge/gap spikes!)
    min_in_w = 0.25 * (L / T) * tot_w
    valid_w = (den_k2 > 1e-12) & (in_w >= min_in_w) & (out_w >= 0.15 * tot_w)

    denom = np.maximum(den_k2, 1e-12)
    amp = np.where(valid_w, (num_sig - base * den_k1) / denom, 0.0)
    var_amp = (1.0 / denom) + ((den_k1 / denom) ** 2) / out_w
    snr = np.where(valid_w, amp / np.sqrt(np.maximum(var_amp, 1e-12)), 0.0)

    pk_off = int(np.argmax(kernel))
    amp_full = np.zeros(T, dtype=np.float64)
    snr_full = np.zeros(T, dtype=np.float64)
    idx_end = min(T, pk_off + n_valid)
    m = idx_end - pk_off
    amp_full[pk_off:idx_end] = amp[:m]
    snr_full[pk_off:idx_end] = snr[:m]
    return amp_full, snr_full


class Whitened3DDetectorV2:
    name = "v2_whitened_3d"
    version = "2.0"

    def __init__(self, n_svd: int = 8, ridge: float = 15.0):
        self.n_svd = n_svd
        self.ridge = ridge

    def _clean_cube(
        self, cube: CutoutCube
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
        t = np.asarray(cube.time, dtype=np.float64)
        f = np.asarray(cube.flux, dtype=np.float64)
        fe = np.asarray(cube.flux_err, dtype=np.float64)
        q = np.asarray(cube.quality, dtype=np.int32)

        good = (q == 0) & np.isfinite(t) & np.all(np.isfinite(f), axis=(1, 2))
        if np.sum(good) < 40:
            return None

        t_g = t[good]
        f_g = f[good]
        fe_g = np.where(np.isfinite(fe[good]) & (fe[good] > 0), fe[good], 1.0)
        order = np.argsort(t_g)
        t_g, f_g, fe_g = t_g[order], f_g[order], fe_g[order]
        T, H, W = f_g.shape

        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        cx, cy = int(round(tx)), int(round(ty))
        if not (2 <= cx <= W - 3 and 2 <= cy <= H - 3):
            return None

        # 1. Identify dead / zero-padded / off-CCD pixels!
        pix_med = np.median(f_g, axis=0)
        pix_mad = np.median(np.abs(f_g - pix_med[None, :, :]), axis=0) * 1.4826
        alive = (pix_med > 1.0) & (pix_mad > 1e-3)
        # Abort if target 3x3 core has dead pixels (e.g. CCD gap/edge like GAL_G938_S23!)
        if np.mean(alive[cy - 1 : cy + 2, cx - 1 : cx + 2]) < 0.85 or np.sum(alive) < 50:
            return None

        # 2. Global Earthshine / high-sky gating BEFORE fitting static image
        raw_sky = np.median(f_g[:, alive], axis=1)
        sky_med = float(np.median(raw_sky))
        sky_mad = float(np.median(np.abs(raw_sky - sky_med))) * 1.4826
        # Frames with > 6*sky_mad (or > +80 e-/s above baseline) suffer severe Earthshine
        glint_sky = (raw_sky - sky_med) > max(6.0 * sky_mad, 40.0)
        quiet_frames = ~glint_sky
        if np.sum(quiet_frames) < 35:
            # Fallback to lowest 60% sky frames
            quiet_frames = raw_sky <= np.percentile(raw_sky, 60)

        f_rel = f_g - raw_sky[:, None, None]
        static_img = np.median(f_rel[quiet_frames], axis=0)
        diff0 = f_rel - static_img[None, :, :]

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        dist_target = np.hypot(xx - tx, yy - ty)

        # 3. Spatial background (2D quadratic) + Image-Gradient Jitter (dI/dx, dI/dy, laplacian)
        # Compute spatial derivatives of the static image (zero out dead edges)
        s_clean = np.where(alive, static_img, 0.0)
        gy, gx = np.gradient(s_clean)
        lap = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
        # Scale derivatives so design matrix is well-conditioned
        gx_n = gx / max(float(np.percentile(np.abs(gx[alive]), 90)), 1.0)
        gy_n = gy / max(float(np.percentile(np.abs(gy[alive]), 90)), 1.0)
        lap_n = lap / max(float(np.percentile(np.abs(lap[alive]), 90)), 1.0)

        xn = (xx - W / 2.0) / (W / 2.0)
        yn = (yy - H / 2.0) / (H / 2.0)
        basis_2d = np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2], axis=-1)

        star_thresh = float(np.percentile(static_img[alive], 65))
        bg_mask = alive & (dist_target > 3.2) & (static_img <= star_thresh)
        if np.sum(bg_mask) < 25:
            bg_mask = alive & (dist_target > 3.2)
        if np.sum(bg_mask) < 15:
            return None

        # Fit 2D polynomial sky on quiet bg_mask pixels
        pinv_poly = np.linalg.pinv(basis_2d[bg_mask])
        c_poly = diff0[:, bg_mask] @ pinv_poly.T
        diff1 = diff0 - np.einsum("tk,hwk->thw", c_poly, basis_2d)

        # Column-strap median subtraction using bg_mask
        for col in range(W):
            cm = bg_mask[:, col]
            if np.sum(cm) >= 3:
                diff1[:, :, col] -= np.median(diff1[:, cm, col], axis=1)[:, None]

        # Fit global spacecraft jitter (dx, dy, focus) using ALL alive off-target pixels (including bright stars!)
        off_alive = alive & (dist_target > 3.2)
        J_all = np.stack([gx_n, gy_n, lap_n], axis=-1)  # (H, W, 3)
        J_off = J_all[off_alive]
        # Weighted least squares favoring pixels with strong gradients (stars!)
        jtj = J_off.T @ J_off + np.eye(3) * 1.0
        j_pinv = np.linalg.solve(jtj, J_off.T)
        c_jit = diff1[:, off_alive] @ j_pinv.T  # (T, 3)
        diff1 = diff1 - np.einsum("tk,hwk->thw", c_jit, J_all)

        # 4. Per-frame spatial noise estimate -> true inverse-variance frame gating
        bg_resid = diff1[:, bg_mask]
        frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
        med_fmad = float(np.median(frame_mad[quiet_frames]))
        bad_frame = glint_sky | (frame_mad > max(3.5 * med_fmad, 5.0))
        active = ~bad_frame
        if np.sum(active) < 35:
            active = frame_mad <= np.percentile(frame_mad, 70)

        # 5. Fast off-target eigendecomposition PLD (10x faster than full SVD!)
        X_raw = diff1[:, off_alive]  # (T, N_off)
        p_scale = np.median(np.abs(X_raw[active]), axis=0) * 1.4826
        v_off = p_scale > 1e-4
        X_std = np.zeros_like(X_raw)
        X_std[:, v_off] = np.clip(X_raw[:, v_off] / p_scale[v_off], -6.0, 6.0)

        # Compute top eigenvectors of X_active^T X_active (N_off x N_off, fast!)
        Xa = X_std[active]
        n_comp = min(self.n_svd, Xa.shape[1] - 1, Xa.shape[0] // 4)
        if n_comp >= 2:
            cov = Xa.T @ Xa
            eigvals, eigvecs = np.linalg.eigh(cov)
            top_v = eigvecs[:, -n_comp:][:, ::-1]  # (N_off, n_comp)
            B = X_std @ top_v
            b_std = np.sqrt(np.mean(B[active] ** 2, axis=0)) + 1e-8
            B = B / b_std[None, :]
            B = np.column_stack([np.ones(T), B])

            Y_flat = diff1.reshape(T, H * W)
            w_fit = active.astype(np.float64)
            BtW = B.T * w_fit[None, :]
            reg = np.eye(B.shape[1]) * self.ridge
            reg[0, 0] = 1e-3
            beta = np.linalg.solve(BtW @ B + reg, BtW @ Y_flat)
            resid_flat = Y_flat - B @ beta

            # Robust Huber pass on target pixels (r <= 3.0 px) so transients aren't absorbed
            tgt_idx = np.where((dist_target <= 3.0).ravel())[0]
            for idx in tgt_idx:
                r0 = resid_flat[:, idx]
                rm = float(np.median(np.abs(r0[active] - np.median(r0[active])))) * 1.4826 + 1e-6
                hub = np.where(np.abs(r0) <= 2.2 * rm, 1.0, (2.2 * rm) / np.maximum(np.abs(r0), 1e-6))
                wi = w_fit * hub
                BtWi = B.T * wi[None, :]
                beta_i = np.linalg.solve(BtWi @ B + reg, BtWi @ Y_flat[:, idx])
                resid_flat[:, idx] = Y_flat[:, idx] - B @ beta_i

            resid = resid_flat.reshape(T, H, W)
        else:
            resid = diff1

        # Zero dead pixels cleanly
        resid[:, ~alive] = 0.0
        psf_sigma = estimate_local_psf_sigma(f_g[active], np.zeros(int(np.sum(active)), dtype=np.int32))
        return t_g, resid, active, frame_mad, psf_sigma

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
        tgt_mad: float,
    ) -> tuple[float, float, float, float]:
        """Compute spatial ePSF match, sub-pixel centroid offset, moving-asteroid LLR, and flare penalty.

        Returns (multiplier in [0, 1], dx, dy, stationary_llr).
        """
        T, H, W = resid_s.shape
        win_half = min(max(0.45 * dur_nom, 0.5), 2.5)
        m_pk = active & (np.abs(t_g - t_peak) <= win_half)
        m_bg = active & (np.abs(t_g - t_peak) > max(2.5 * dur_nom, 4.0))
        if np.sum(m_pk) < 3:
            return 0.0, 0.0, 0.0, 0.0

        # Peak difference image minus out-of-burst baseline image
        img_pk = np.median(resid_s[m_pk], axis=0)
        if np.sum(m_bg) >= 15:
            img_pk = img_pk - np.median(resid_s[m_bg], axis=0)

        # 1. Fast vectorized 2D ePSF centroid search around (tx, ty) on 7x7 sub-stamp
        cx, cy = int(round(tx)), int(round(ty))
        y0s, y1s = max(0, cy - 3), min(H, cy + 4)
        x0s, x1s = max(0, cx - 3), min(W, cx + 4)
        patch = img_pk[y0s:y1s, x0s:x1s]
        pyg, pxg = np.mgrid[y0s:y1s, x0s:x1s].astype(np.float64)
        fwhm = 2.355 * psf_sigma
        alpha = fwhm / (2.0 * np.sqrt(2.0 ** (1.0 / 3.2) - 1.0))

        offs = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0])
        ox_g, oy_g = np.meshgrid(offs, offs)
        ox_f, oy_f = ox_g.ravel(), oy_g.ravel()  # (49,)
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
        ring_mask = (rr >= 2.2) & (rr <= 4.0)
        ring_med = float(np.median(img_pk[ring_mask])) if np.any(ring_mask) else 0.0
        peak_pix_val = float(img_pk[cy, cx])
        if peak_pix_val <= 0 or (ring_med > 0.45 * peak_pix_val and ring_med > 0.5):
            return 0.05, best_ox, best_oy, -5.0

        if r_off > 1.35:
            return 0.15, best_ox, best_oy, -3.0

        # 2. Fast Moving-Asteroid 3D Kinematic Test (subsampled to 2-hour bins -> ~40 frames!)
        m_loc = active & (np.abs(t_g - t_peak) <= 3.5)
        stat_llr = 0.0
        if np.sum(m_loc) >= 15:
            idx_loc = np.where(m_loc)[0]
            # Stride to at most ~45 frames across the 7-day window (more than enough to track asteroids!)
            stride = max(1, len(idx_loc) // 45)
            idx_loc = idx_loc[::stride]
            t_loc = t_g[idx_loc] - t_peak
            y0, y1 = max(0, cy - 4), min(H, cy + 5)
            x0, x1 = max(0, cx - 4), min(W, cx + 5)
            sc = resid_s[idx_loc, y0:y1, x0:x1]
            if np.sum(m_bg) >= 15:
                sc = sc - np.median(resid_s[m_bg, y0:y1, x0:x1], axis=0)[None, :, :]
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float64)

            w_stat = np.exp(-0.5 * (t_loc / 1.0) ** 2)
            p_stat = (1.0 + ((sx - (tx + best_ox)) ** 2 + (sy - (ty + best_oy)) ** 2) / (alpha**2)) ** (-3.2)
            p_stat /= max(float(np.sum(p_stat)), 1e-9)
            T_stat = w_stat[:, None, None] * p_stat[None, :, :]
            e_stat = float(np.sum(sc * T_stat)) / np.sqrt(max(float(np.sum(T_stat**2)), 1e-9))

            # Compact 3 speeds x 10 angles = 30 tracks on ~45 frames (takes <1.5 ms!)
            best_e_move = -1e9
            for speed in (0.45, 0.85, 1.55):
                for ang in np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False):
                    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
                    xt = (tx + best_ox) + vx * t_loc
                    yt = (ty + best_oy) + vy * t_loc
                    in_box = (xt >= x0 + 0.5) & (xt <= x1 - 1.5) & (yt >= y0 + 0.5) & (yt <= y1 - 1.5)
                    if np.sum(in_box) < 6:
                        continue
                    dxm = sx[None, :, :] - xt[in_box, None, None]
                    dym = sy[None, :, :] - yt[in_box, None, None]
                    pm = (1.0 + (dxm**2 + dym**2) / (alpha**2)) ** (-3.2)
                    pm /= np.maximum(np.sum(pm, axis=(1, 2), keepdims=True), 1e-9)
                    em = float(np.sum(sc[in_box] * pm)) / np.sqrt(max(float(np.sum(pm**2)), 1e-9))
                    if em > best_e_move:
                        best_e_move = em

            stat_llr = float(e_stat - best_e_move)
            if best_e_move > 1.12 * max(e_stat, 0.0) and (best_e_move - e_stat) > 1.5 * tgt_mad:
                return 0.05, best_ox, best_oy, stat_llr

        # 3. Short M-dwarf Flare Duration Veto
        m_core = active & (np.abs(t_g - t_peak) <= 0.20)
        m_wing = active & (np.abs(t_g - t_peak) >= 0.35) & (np.abs(t_g - t_peak) <= 2.2)
        m_far = active & (np.abs(t_g - t_peak) > 5.0)
        if np.sum(m_core) >= 2 and np.sum(m_wing) >= 6:
            base_far = float(np.median(lc_tgt[m_far])) if np.sum(m_far) >= 15 else float(np.median(lc_tgt[active]))
            f_core = float(np.median(lc_tgt[m_core])) - base_far
            f_wing_hi = float(np.percentile(lc_tgt[m_wing], 75)) - base_far
            f_wing_med = float(np.median(lc_tgt[m_wing])) - base_far
            if f_core > 3.5 * tgt_mad and f_wing_med < 0.12 * f_core and f_wing_hi < 0.22 * f_core:
                return 0.08, best_ox, best_oy, stat_llr

        return 1.0, best_ox, best_oy, stat_llr

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        cleaned = self._clean_cube(cube)
        if cleaned is None:
            return []
        t_g, resid, active, frame_mad, psf_sigma = cleaned
        T, H, W = resid.shape
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])
        resid_s = float(sign) * resid

        psf = make_tess_epsf((H, W), tx, ty, sigma=psf_sigma, oversample=3)
        psf_norm = float(np.sum(psf**2))
        lc_tgt = np.einsum("thw,hw->t", resid_s, psf) / max(psf_norm, 1e-9)

        tgt_mad = float(np.median(np.abs(lc_tgt[active] - np.median(lc_tgt[active])))) * 1.4826
        if not np.isfinite(tgt_mad) or tgt_mad <= 1e-6:
            return []
        med_fmad = float(np.median(frame_mad[active])) + 1e-6
        sigma_t = tgt_mad * np.maximum(frame_mad / med_fmad, 0.8)
        w = np.where(active, 1.0 / np.maximum(sigma_t**2, 1e-12), 0.0)

        # 8 off-target quiet sky LCs for empirical red-noise floor calibration
        off_lcs = []
        for oy in (2, 7, 13):
            for ox in (2, 7, 13):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 4.0:
                    p_o = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    lc_o = np.einsum("thw,hw->t", resid_s, p_o) / max(float(np.sum(p_o**2)), 1e-9)
                    o_mad = float(np.median(np.abs(lc_o[active] - np.median(lc_o[active])))) * 1.4826
                    if o_mad > 1e-4:
                        w_o = np.where(active, 1.0 / np.maximum((o_mad * np.maximum(frame_mad / med_fmad, 0.8)) ** 2, 1e-12), 0.0)
                        off_lcs.append((lc_o, w_o))

        dts = np.diff(t_g)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        templates = _build_templates(dt_med)
        raw_cands: list[tuple[float, str, float, int, float, float]] = []

        for tag, kern, dur_nom in templates:
            amp, snr_raw = _correlate_gls(lc_tgt, w, kern)

            off_scales = []
            for lc_o, w_o in off_lcs:
                _, snr_o = _correlate_gls(lc_o, w_o, kern)
                sa = snr_o[active]
                if len(sa) > 20:
                    sm = float(np.median(sa))
                    smad = float(np.median(np.abs(sa - sm))) * 1.4826
                    if np.isfinite(smad):
                        off_scales.append(smad)

            sa_tgt = snr_raw[active]
            t_med = float(np.median(sa_tgt))
            neg_dev = t_med - sa_tgt[sa_tgt <= t_med]
            tgt_neg_mad = float(np.median(neg_dev)) * 1.4826 if len(neg_dev) >= 10 else 1.0

            emp_scale = max(
                1.0,
                float(np.median(off_scales)) if off_scales else 1.0,
                tgt_neg_mad,
            )

            z_cal = np.where(active, (snr_raw - t_med) / emp_scale, -np.inf)
            pk_idx = int(np.argmax(z_cal))
            pk_z = float(z_cal[pk_idx])
            pk_amp = float(amp[pk_idx])
            if np.isfinite(pk_z) and pk_amp > 0 and pk_z > 1.5:
                raw_cands.append((pk_z, tag, dur_nom, pk_idx, pk_amp, emp_scale))

        if not raw_cands:
            return []

        # Run 2D/3D veto ONLY on top-2 strongest candidates (1 per track or top-2 overall)
        raw_cands.sort(key=lambda x: -x[0])
        best_ev: CandidateEvent | None = None
        seen_t: list[float] = []
        veto_evals = 0
        for pk_z, tag, dur_nom, pk_idx, pk_amp, emp_scale in raw_cands:
            tp = float(t_g[pk_idx])
            if veto_evals >= 2 and any(abs(tp - st) < 1.5 for st in seen_t):
                continue
            mult, dx, dy, stat_llr = self._spatial_and_kinematic_veto(
                t_g, resid_s, active, tx, ty, tp, dur_nom, psf_sigma, lc_tgt, tgt_mad
            )
            seen_t.append(tp)
            veto_evals += 1
            final_score = pk_z * mult
            track = "kn_fast" if tag.startswith("kn_") else "sn_slow"
            ev = CandidateEvent(
                cube_id=cube.cube_id,
                score=final_score,
                t_peak=tp,
                t_start=float(t_g[max(0, pk_idx - int(round(dur_nom / dt_med)))]),
                duration_days=dur_nom,
                peak_flux_eps=pk_amp,
                peak_mag=float(flux_eps_to_mag(pk_amp, zp=cube.zp_tess)),
                track=track,
                centroid_dx=dx,
                centroid_dy=dy,
                stationary_llr=stat_llr,
                diagnostics={"template": tag, "emp_scale": round(emp_scale, 2), "raw_z": round(pk_z, 2), "veto_mult": mult},
            )
            if best_ev is None or ev.score > best_ev.score:
                best_ev = ev
            if veto_evals >= 3:
                break

        return [best_ev] if best_ev is not None else []
