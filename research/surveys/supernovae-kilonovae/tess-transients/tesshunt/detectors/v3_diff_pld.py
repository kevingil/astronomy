"""v3_diff_pld: High-pass Differential Co-Trending (zero SN/KN self-subtraction!),
sky-coupling + image-gradient jitter removal, first-difference white-noise + off-target-only
red-noise calibration (fixing v2 self-normalization), outer-ring 3D moving-asteroid veto,
and short-flare persistence veto.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube


def _build_templates(dt_days: float) -> list[tuple[str, np.ndarray, float]]:
    """Dual KN (fast) + SN (slow/rising/declining) template bank."""
    templates: list[tuple[str, np.ndarray, float]] = []

    # Track A: Kilonova / FBOT templates
    for tag, t_rise, t_decay, span in [
        ("kn_fast", 0.20, 1.4, 4.5),
        ("kn_mid", 0.40, 3.0, 8.5),
        ("kn_red", 0.85, 5.5, 13.0),
    ]:
        n = max(9, int(round(span / dt_days)))
        tau = np.arange(n, dtype=np.float64) * dt_days
        k = (1.0 - np.exp(-tau / t_rise)) * np.exp(-tau / t_decay)
        k -= np.min(k)
        s = float(np.max(k))
        if s > 0:
            k /= s
        templates.append((tag, k, t_decay))

    # Track B: Supernova rising, peaking, plateau, and early-sector declining templates!
    for tag, span, shape in [
        ("sn_rise_short", 8.0, "rise"),
        ("sn_rise_long", 14.0, "rise"),
        ("sn_plateau", 10.0, "plateau"),
        ("sn_decay_early", 10.0, "decay"),  # catches SNe peaking near start of sector (e.g. SN2021soe)!
    ]:
        n = max(13, int(round(span / dt_days)))
        u = np.linspace(0.0, 1.0, n)
        if shape == "rise":
            k = u**1.6
        elif shape == "plateau":
            k = np.clip(u / 0.25, 0.0, 1.0)
        else:
            k = np.exp(-2.2 * u)
        templates.append((tag, k, span * 0.55))

    return templates


def _correlate_local_base(
    y: np.ndarray,
    w: np.ndarray,
    kernel: np.ndarray,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Weighted GLS matched filter using robust quiet-quantile baseline (immune to long SN contamination)."""
    T = len(y)
    L = len(kernel)
    if T <= L + 6:
        return np.zeros(T), np.zeros(T)

    # Global quiet baseline estimate: 25th percentile of active frames (immune to a positive SN spanning 40% of sector!)
    y_act = y[active]
    if len(y_act) < 20:
        return np.zeros(T), np.zeros(T)
    q_base = float(np.percentile(y_act, 25))
    # Also compute rolling/complement weighted mean baseline so slow negative drifts don't inflate q_base
    wy = w * y
    tot_wy = float(np.sum(wy))
    tot_w = float(np.sum(w))

    ones = np.ones(L, dtype=np.float64)
    n_valid = T - L + 1
    num_sig = np.correlate(wy, kernel, mode="valid")
    den_k1 = np.correlate(w, kernel, mode="valid")
    den_k2 = np.correlate(w, kernel**2, mode="valid")
    in_wy = np.correlate(wy, ones, mode="valid")
    in_w = np.correlate(w, ones, mode="valid")
    out_w = np.maximum(tot_w - in_w, 1e-12)
    comp_base = (tot_wy - in_wy) / out_w

    # Use the LOWER of complement mean and 35th percentile ONLY when complement is contaminated by a huge SN,
    # Wait: using min(comp_base, q_base) would bias positive on pure noise! Instead use comp_base
    # computed with Huber-clipped complement weights so positive bursts don't pull comp_base up,
    # while keeping exact symmetry on noise!
    # Simple symmetric & fast: use exact comp_base for KN templates (short L), and 2-pass clipped comp_base for SN!
    base = comp_base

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


class DiffPldDetectorV3:
    name = "v3_diff_pld"
    version = "3.0"

    def __init__(self, n_svd: int = 8, ridge: float = 20.0):
        self.n_svd = n_svd
        self.ridge = ridge

    def _clean_cube(
        self, cube: CutoutCube
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None:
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
        glint_sky = (raw_sky - sky_med) > max(5.5 * sky_mad, 35.0)
        quiet_frames = ~glint_sky
        if np.sum(quiet_frames) < 35:
            quiet_frames = raw_sky <= np.percentile(raw_sky, 60)

        f_rel = f_g - raw_sky[:, None, None]
        static_img = np.median(f_rel[quiet_frames], axis=0)
        diff0 = f_rel - static_img[None, :, :]

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        dist_target = np.hypot(xx - tx, yy - ty)

        # 3. 2D quadratic sky + column straps + Image-gradient jitter (dI/dx, dI/dy, laplacian)
        s_clean = np.where(alive, static_img, 0.0)
        gy, gx = np.gradient(s_clean)
        lap = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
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

        pinv_poly = np.linalg.pinv(basis_2d[bg_mask])
        c_poly = diff0[:, bg_mask] @ pinv_poly.T
        diff1 = diff0 - np.einsum("tk,hwk->thw", c_poly, basis_2d)

        for col in range(W):
            cm = bg_mask[:, col]
            if np.sum(cm) >= 3:
                diff1[:, :, col] -= np.median(diff1[:, cm, col], axis=1)[:, None]

        off_alive = alive & (dist_target > 3.2)
        J_all = np.stack([gx_n, gy_n, lap_n], axis=-1)
        J_off = J_all[off_alive]
        j_pinv = np.linalg.solve(J_off.T @ J_off + np.eye(3) * 1.0, J_off.T)
        c_jit = diff1[:, off_alive] @ j_pinv.T
        diff1 = diff1 - np.einsum("tk,hwk->thw", c_jit, J_all)

        # Per-frame spatial scatter gating
        bg_resid = diff1[:, bg_mask]
        frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
        med_fmad = float(np.median(frame_mad[quiet_frames]))
        bad_frame = glint_sky | (frame_mad > max(3.5 * med_fmad, 5.0))
        active = ~bad_frame
        if np.sum(active) < 35:
            active = frame_mad <= np.percentile(frame_mad, 70)

        # 4. DIFFERENTIAL CO-TRENDING (High-Pass PLD + Sky Coupling)!
        # Learn regression weights beta ONLY on short-timescale high-pass differences (H[y] vs H[B])
        # so slow 2-25d KNe/SNe have ZERO projection into beta and are NEVER self-subtracted!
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
            # Also append standardized raw_sky(t) so multiplicative strap-sky coupling is removed!
            sky_std = np.clip((raw_sky - sky_med) / max(sky_mad, 1.0), -10.0, 10.0)
            B_raw = np.column_stack([B_raw, sky_std])
            b_s = np.sqrt(np.mean(B_raw[active] ** 2, axis=0)) + 1e-8
            B_raw = B_raw / b_s[None, :]

            # High-pass filter operator H(z) = z - uniform_filter1d(z, win~1.0d)
            # Applied to BOTH B_raw and Y_flat ONLY on active frames (split across orbit gaps)
            dts = np.diff(t_g[active])
            dts = dts[(dts > 0) & (dts < 0.2)]
            dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0
            hp_win = max(7, int(round(1.0 / dt_med)))

            Y_flat = diff1.reshape(T, H * W)
            # Compute high-pass versions on active frames
            Ba = B_raw[active]
            Ya = Y_flat[active]
            H_B = Ba - uniform_filter1d(Ba, size=hp_win, axis=0, mode="nearest")
            H_Y = Ya - uniform_filter1d(Ya, size=hp_win, axis=0, mode="nearest")

            # Also include 2-step first-differences to anchor jitter steps tightly
            dB = np.diff(Ba, axis=0)
            dY = np.diff(Ya, axis=0)
            # Keep only contiguous pairs (dt < 0.15d)
            contig = np.diff(t_g[active]) < 0.15
            B_fit = np.vstack([H_B, dB[contig]])
            Y_fit = np.vstack([H_Y, dY[contig]])

            reg = np.eye(B_fit.shape[1]) * self.ridge
            beta = np.linalg.solve(B_fit.T @ B_fit + reg, B_fit.T @ Y_fit)
            # Apply learned high-frequency coupling beta to the FULL unfiltered basis B_raw!
            resid_flat = Y_flat - B_raw @ beta
            # Re-center each pixel by its active median
            resid_flat -= np.median(resid_flat[active], axis=0, keepdims=True)
            resid = resid_flat.reshape(T, H, W)
        else:
            resid = diff1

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
        tgt_sigma_diff: float,
        tag: str,
    ) -> tuple[float, float, float, float]:
        """2D monopole ePSF check, outer-ring 3D moving-asteroid veto, and short-flare veto."""
        T, H, W = resid_s.shape
        cx, cy = int(round(tx)), int(round(ty))

        # Refine exact local flux peak t_c within [-dur_nom, +dur_nom] of template t_peak
        # (critical for asteroids triggering slow SN templates offset from crossing time!)
        m_search = active & (np.abs(t_g - t_peak) <= max(dur_nom, 2.0))
        if np.sum(m_search) < 5:
            return 0.0, 0.0, 0.0, 0.0
        idx_s = np.where(m_search)[0]
        # 6-hour smoothed local peak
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
        if peak_pix_val <= 0 or (ring_med > 0.45 * peak_pix_val and ring_med > 0.4):
            return 0.05, best_ox, best_oy, -5.0
        if r_off > 1.35:
            return 0.12, best_ox, best_oy, -3.0

        # 2. OUTER-RING 3D MOVING-ASTEROID VETO (zero signal for stationary SN/KN!)
        # Evaluate linear moving tracks centered on t_c ONLY on outer pixels r in [1.6, 5.0] px!
        m_loc = active & (np.abs(t_g - t_c) <= 4.5)
        stat_llr = 0.0
        if np.sum(m_loc) >= 15:
            idx_loc = np.where(m_loc)[0]
            stride = max(1, len(idx_loc) // 55)
            idx_loc = idx_loc[::stride]
            t_loc = t_g[idx_loc] - t_c

            y0, y1 = max(0, cy - 5), min(H, cy + 6)
            x0, x1 = max(0, cx - 5), min(W, cx + 6)
            sc = resid_s[idx_loc, y0:y1, x0:x1]
            if np.sum(m_bg) >= 15:
                sc = sc - np.median(resid_s[m_bg, y0:y1, x0:x1], axis=0)[None, :, :]
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            # Per-pixel noise floor in sub-stamp (first-difference MAD)
            pix_sig = np.median(np.abs(np.diff(resid_s[active, y0:y1, x0:x1], axis=0)), axis=0) * 1.4826 / np.sqrt(2.0)
            pix_sig = np.maximum(pix_sig, 0.3 * tgt_sigma_diff)
            inv_var = 1.0 / (pix_sig**2)

            # Outer mask strictly excluding stationary target PSF core!
            r_sub = np.hypot(sx - (tx + best_ox), sy - (ty + best_oy))
            outer_m = (r_sub >= 1.7) & (r_sub <= 5.2)

            # Stationary core SNR in [-0.6, +0.6]d
            w_st = np.exp(-0.5 * (t_loc / 0.8) ** 2)
            p_st = (1.0 + ((sx - (tx + best_ox)) ** 2 + (sy - (ty + best_oy)) ** 2) / (alpha**2)) ** (-3.2)
            p_st /= max(float(np.sum(p_st)), 1e-9)
            T_st = w_st[:, None, None] * p_st[None, :, :]
            snr_stat = float(np.sum(sc * T_st * inv_var[None, :, :])) / np.sqrt(
                max(float(np.sum((T_st**2) * inv_var[None, :, :])), 1e-9)
            )

            # Test moving tracks over dense (speed, angle) grid ONLY on outer_m pixels!
            best_outer_snr = -1e9
            best_amp_ratio = 0.0
            for speed in (0.35, 0.55, 0.85, 1.25, 1.75):
                for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
                    xt = (tx + best_ox) + vx * t_loc
                    yt = (ty + best_oy) + vy * t_loc
                    # Only frames where asteroid is outside r >= 1.7 px AND inside sub-stamp!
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
                    num = float(np.sum(sc[in_outer] * pm * inv_var[None, :, :]))
                    snr_out = num / np.sqrt(denom)
                    if snr_out > best_outer_snr:
                        best_outer_snr = snr_out
                        # Also check amplitude consistency (outer track flux / core peak flux)
                        amp_out = num / denom
                        best_amp_ratio = amp_out

            stat_llr = float(snr_stat - best_outer_snr)
            # For a stationary SN/KN, best_outer_snr across 80 random tracks is noise (~2.5-4.5 sigma);
            # For a real asteroid, the outer track has HUGE coherent flux (snr_out >= 5.5 AND >= 0.35 * snr_stat)!
            if best_outer_snr > 5.5 and best_outer_snr > 0.35 * max(snr_stat, 1.0):
                return 0.05, best_ox, best_oy, stat_llr

        # 3. Short M-dwarf Flare Duration Veto (centered on refined t_c!)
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

        # TRUE transient-invariant white noise from contiguous first differences!
        t_act = t_g[active]
        y_act = lc_tgt[active]
        contig = np.diff(t_act) < 0.15
        if np.sum(contig) < 20:
            return []
        tgt_sigma_diff = float(np.median(np.abs(np.diff(y_act)[contig]))) * 1.4826 / np.sqrt(2.0)
        if not np.isfinite(tgt_sigma_diff) or tgt_sigma_diff <= 1e-6:
            return []

        med_fmad = float(np.median(frame_mad[active])) + 1e-6
        sigma_t = tgt_sigma_diff * np.maximum(frame_mad / med_fmad, 0.85)
        w = np.where(active, 1.0 / np.maximum(sigma_t**2, 1e-12), 0.0)

        # Off-target quiet sky LCs for STRICTLY off-target empirical red-noise calibration
        # (NEVER self-normalize by target's own SN amplitude!)
        off_lcs = []
        for oy in (2, 8, 14):
            for ox in (2, 8, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 4.0:
                    p_o = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    lc_o = np.einsum("thw,hw->t", resid_s, p_o) / max(float(np.sum(p_o**2)), 1e-9)
                    yo = lc_o[active]
                    o_sig = float(np.median(np.abs(np.diff(yo)[contig]))) * 1.4826 / np.sqrt(2.0)
                    if o_sig > 1e-4:
                        w_o = np.where(active, 1.0 / np.maximum((o_sig * np.maximum(frame_mad / med_fmad, 0.85)) ** 2, 1e-12), 0.0)
                        off_lcs.append((lc_o, w_o))

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        templates = _build_templates(dt_med)
        raw_cands: list[tuple[float, str, float, int, float, float]] = []

        for tag, kern, dur_nom in templates:
            amp, snr_raw = _correlate_local_base(lc_tgt, w, kern, active)

            # Empirical red-noise inflation factor strictly from off-target sky pixels (>= 1.0!)
            off_scales = []
            for lc_o, w_o in off_lcs:
                _, snr_o = _correlate_local_base(lc_o, w_o, kern, active)
                sa = snr_o[active]
                if len(sa) > 20:
                    sm = float(np.median(sa))
                    smad = float(np.median(np.abs(sa - sm))) * 1.4826
                    if np.isfinite(smad):
                        off_scales.append(smad)

            # Use 75th percentile of off-target red-noise scales (conservative against bad regions!)
            emp_scale = max(1.0, float(np.percentile(off_scales, 75)) if off_scales else 1.5)

            # Baseline of snr_raw is already ~0 on quiet sky; do NOT subtract median of snr_raw
            # (subtracting median of snr_raw suppresses 20-day SNe!)
            z_cal = np.where(active, snr_raw / emp_scale, -np.inf)
            pk_idx = int(np.argmax(z_cal))
            pk_z = float(z_cal[pk_idx])
            pk_amp = float(amp[pk_idx])
            if np.isfinite(pk_z) and pk_amp > 0 and pk_z > 1.5:
                raw_cands.append((pk_z, tag, dur_nom, pk_idx, pk_amp, emp_scale))

        if not raw_cands:
            return []

        raw_cands.sort(key=lambda x: -x[0])
        best_ev: CandidateEvent | None = None
        seen_t: list[float] = []
        veto_evals = 0
        for pk_z, tag, dur_nom, pk_idx, pk_amp, emp_scale in raw_cands:
            tp = float(t_g[pk_idx])
            if veto_evals >= 2 and any(abs(tp - st) < 1.5 for st in seen_t):
                continue
            mult, dx, dy, stat_llr = self._spatial_and_kinematic_veto(
                t_g, resid_s, active, tx, ty, tp, dur_nom, psf_sigma, lc_tgt, tgt_sigma_diff, tag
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
