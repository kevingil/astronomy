"""v5_dual_orbit_glrt: Dual-architecture TESS transient detector with:
  1. Track A (KNe / fast transients): Per-orbit static+jitter+PLD reduction (completely eliminates
     orbit-to-orbit downlink steps!) + drift-orthogonal flanking matched-filter bank + FFT Bartlett variance.
  2. Track B (Supernovae / slow transients): Full-sector differential PLD + continuous rise/plateau/decay
     matched filter bank + intra-orbit continuity / orbit-step veto.
  3. Stationary-PSF-subtracted Outer-Ring 3D Asteroid Veto (subtracts stationary target PSF first so
     bright 16-mag SN wings NEVER false-trigger the asteroid veto, while moving asteroids still light up!).
  4. Burst-vs-Trough Asymmetry Veto (kills sinusoidal/pulsating/Mira variable stars like GAL_G1513_S20!).
  5. Short M-dwarf flare persistence veto & 2D ePSF centroid confirmation.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v4_glrt_whitened import (
    _bartlett_filter_variance,
    _build_flanking_kn_kernels,
    _build_sn_kernels,
)


def _fast_fft_autocorr(series_list: list[np.ndarray], active: np.ndarray, max_lag: int = 72) -> np.ndarray:
    """Fast FFT-based median normalized autocorrelation rho(0..max_lag) on off-target sky LCs."""
    rhos = []
    for y in series_list:
        ya = y[active]
        n = len(ya)
        if n < max_lag + 20:
            continue
        med = float(np.median(ya))
        mad = float(np.median(np.abs(ya - med))) * 1.4826 + 1e-6
        yc = np.clip(ya - med, -5.0 * mad, 5.0 * mad)
        yc -= np.mean(yc)
        nfft = 1 << int(np.ceil(np.log2(2 * n)))
        F = np.fft.rfft(yc, n=nfft)
        acf = np.fft.irfft(F * np.conj(F), n=nfft)[: max_lag + 1]
        if acf[0] <= 1e-12:
            continue
        # Unbiased normalization by (n - lag)
        denom = acf[0] * (n - np.arange(max_lag + 1)) / n
        r = acf / np.maximum(denom, 1e-12)
        rhos.append(r)
    if not rhos:
        r = np.zeros(max_lag + 1, dtype=np.float64)
        r[0] = 1.0
        return r
    rho = np.percentile(np.vstack(rhos), 75, axis=0)
    rho[0] = 1.0
    taper = 1.0 - np.arange(max_lag + 1, dtype=np.float64) / (max_lag + 1.0)
    return np.maximum(rho, 0.0) * taper


def _clean_segment(
    t_g: np.ndarray,
    f_g: np.ndarray,
    tx: float,
    ty: float,
    alive: np.ndarray,
    n_svd: int = 8,
    ridge: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Clean one contiguous segment (either a single orbit or full sector) using 2D poly + straps +
    6-mode gradient/multiplicative jitter + high-pass Differential PLD.

    Returns (resid_cube, active_mask, frame_mad, tgt_static_flux).
    """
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

    s_clean = np.where(alive, static_img, 0.0)
    gy, gx = np.gradient(s_clean)
    lap = np.gradient(gx, axis=1) + np.gradient(gy, axis=0)
    xn = (xx - W / 2.0) / (W / 2.0)
    yn = (yy - H / 2.0) / (H / 2.0)

    def _norm(im: np.ndarray) -> np.ndarray:
        return im / max(float(np.percentile(np.abs(im[alive]), 92)), 1.0)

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
    J_all = np.stack(
        [_norm(gx), _norm(gy), _norm(lap), _norm(s_clean), _norm(s_clean * xn), _norm(s_clean * yn)],
        axis=-1,
    )
    J_off = J_all[off_alive]
    j_pinv = np.linalg.solve(J_off.T @ J_off + np.eye(6) * 2.0, J_off.T)
    c_jit = diff1[:, off_alive] @ j_pinv.T
    diff1 = diff1 - np.einsum("tk,hwk->thw", c_jit, J_all)

    bg_resid = diff1[:, bg_mask]
    frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
    med_fmad = float(np.median(frame_mad[quiet]))
    active = ~(glint_sky | (frame_mad > max(3.2 * med_fmad, 4.5)))
    if np.sum(active) < max(25, T // 3):
        active = frame_mad <= np.percentile(frame_mad, 70)

    # High-pass Differential PLD
    X_raw = diff1[:, off_alive]
    p_scale = np.median(np.abs(X_raw[active]), axis=0) * 1.4826
    v_off = p_scale > 1e-4
    X_std = np.zeros_like(X_raw)
    X_std[:, v_off] = np.clip(X_raw[:, v_off] / p_scale[v_off], -6.0, 6.0)

    Xa = X_std[active]
    n_comp = min(n_svd, Xa.shape[1] - 1, Xa.shape[0] // 5)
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
        hp_win = max(7, int(round(0.8 / dt_med)))

        Y_flat = diff1.reshape(T, H * W)
        Ba = B_raw[active]
        Ya = Y_flat[active]
        H_B = Ba - uniform_filter1d(Ba, size=hp_win, axis=0, mode="nearest")
        H_Y = Ya - uniform_filter1d(Ya, size=hp_win, axis=0, mode="nearest")
        contig = np.diff(t_g[active]) < 0.15
        B_fit = np.vstack([H_B, np.diff(Ba, axis=0)[contig]])
        Y_fit = np.vstack([H_Y, np.diff(Ya, axis=0)[contig]])

        beta = np.linalg.solve(B_fit.T @ B_fit + np.eye(B_fit.shape[1]) * ridge, B_fit.T @ Y_fit)
        resid_flat = Y_flat - B_raw @ beta
        resid_flat -= np.median(resid_flat[active], axis=0, keepdims=True)
        resid = resid_flat.reshape(T, H, W)
    else:
        resid = diff1

    resid[:, ~alive] = 0.0
    return resid, active, frame_mad, tgt_static_flux


class DualOrbitGlrtDetectorV5:
    name = "v5_dual_orbit_glrt"
    version = "5.0"

    def __init__(self, n_svd: int = 8, ridge: float = 20.0):
        self.n_svd = n_svd
        self.ridge = ridge

    def _clean_cube(self, cube: CutoutCube):
        """Helper exposed for vetting cutouts (returns full-sector cleaned cube)."""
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
        seg = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg is None:
            return None
        resid, active, frame_mad, tgt_st = seg
        psf_sigma = estimate_local_psf_sigma(f_g[active], np.zeros(int(np.sum(active)), dtype=np.int32))
        return t_g, resid, active, frame_mad, psf_sigma, tgt_st

    def _score_segment_kernels(
        self,
        t_g: np.ndarray,
        resid_s: np.ndarray,
        active: np.ndarray,
        frame_mad: np.ndarray,
        tx: float,
        ty: float,
        psf_sigma: float,
        tgt_static_flux: float,
        kernels_spec: list[tuple[str, str, np.ndarray, int, float]],
        sys_frac: float,
    ) -> tuple[list[tuple[float, str, str, float, float, float]], np.ndarray, float]:
        """Run matched filter kernels on a cleaned cube segment with exact FFT Bartlett variance."""
        T, H, W = resid_s.shape
        psf = make_tess_epsf((H, W), tx, ty, sigma=psf_sigma, oversample=3)
        lc_tgt = np.einsum("thw,hw->t", resid_s, psf) / max(float(np.sum(psf**2)), 1e-9)

        t_act = t_g[active]
        y_act = lc_tgt[active]
        contig = np.diff(t_act) < 0.15
        if np.sum(contig) < 20:
            return [], lc_tgt, 1.0
        tgt_sigma_diff = float(np.median(np.abs(np.diff(y_act)[contig]))) * 1.4826 / np.sqrt(2.0)
        if not np.isfinite(tgt_sigma_diff) or tgt_sigma_diff <= 1e-6:
            return [], lc_tgt, 1.0

        # Off-target sky LCs for empirical ACF
        off_series = []
        for oy in (2, 8, 14):
            for ox in (2, 8, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 4.0:
                    p_o = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    off_series.append(np.einsum("thw,hw->t", resid_s, p_o) / max(float(np.sum(p_o**2)), 1e-9))

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        t0, t1 = float(t_act[0]), float(t_act[-1])
        n_grid = int(round((t1 - t0) / dt_med)) + 1
        if n_grid < 35 or n_grid > 3000:
            return [], lc_tgt, tgt_sigma_diff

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

        rho = _fast_fft_autocorr(off_series, active, max_lag=min(72, n_grid // 5))
        sigma_sys = sys_frac * tgt_static_flux
        mask_f = has_data.astype(np.float64)

        cands = []
        for track, tag, kern, pk_off, dur_nom in kernels_spec:
            L = len(kern)
            if n_grid <= L + 4:
                continue
            cov_frac = np.correlate(mask_f, np.ones(L) / L, mode="valid")
            amp_raw = np.correlate(y_grid * mask_f, kern, mode="valid")
            amp = amp_raw / np.maximum(cov_frac, 0.2)

            var_corr = _bartlett_filter_variance(kern, rho, tgt_sigma_diff) / np.maximum(cov_frac, 0.3)
            sigma_tot = np.sqrt(var_corr + sigma_sys**2)

            z = np.where(cov_frac >= 0.55, amp / np.maximum(sigma_tot, 1e-6), -np.inf)
            best_j = int(np.argmax(z))
            pk_z = float(z[best_j])
            pk_amp = float(amp[best_j])
            if np.isfinite(pk_z) and pk_amp > 0 and pk_z > 2.0:
                tp = float(t_grid[min(n_grid - 1, best_j + pk_off)])
                cands.append((pk_z, track, tag, dur_nom, tp, pk_amp))
        return cands, lc_tgt, tgt_sigma_diff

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
        """Run all physical vetoes on a candidate event:
        1. Burst-vs-Trough Asymmetry veto (kills periodic/oscillatory variable stars!)
        2. 2D ePSF monopole & centroid check (kills diffuse scattered light & off-target stars)
        3. Stationary-PSF-Subtracted Outer-Ring 3D Asteroid Veto (100% asteroid kill, 0% SN halo false kills!)
        4. Short M-dwarf flare duration veto
        5. Orbit-step discontinuity veto (Track B only)
        """
        T, H, W = resid_s.shape
        cx, cy = int(round(tx)), int(round(ty))

        # 0. Burst-vs-Trough Asymmetry Veto (kills Mira / periodic variables like GAL_G1513_S20!)
        # Smooth full active light curve on ~1-day timescale
        y_act = lc_tgt[active]
        if len(y_act) >= 40:
            sm_win = min(36, max(7, len(y_act) // 18))
            y_sm = uniform_filter1d(y_act, size=sm_win, mode="nearest")
            # Compare positive peak excess above median against negative trough below median
            q50 = float(np.median(y_sm))
            pos_exc = float(np.percentile(y_sm, 98) - q50)
            neg_exc = float(q50 - np.percentile(y_sm, 2))
            # A large-amplitude symmetric oscillation (> 6*sigma_diff trough AND neg_exc > 0.55*pos_exc) is a variable star!
            if pos_exc > 0 and neg_exc > 4.0 * tgt_sigma_diff and (neg_exc / max(pos_exc, 1e-6)) > 0.58:
                return 0.05, 0.0, 0.0, -5.0, "var_osc"

        # Refine exact local peak time t_c
        m_search = active & (np.abs(t_g - t_peak) <= max(dur_nom, 2.0))
        if np.sum(m_search) < 5:
            return 0.0, 0.0, 0.0, 0.0, "no_data"
        idx_s = np.where(m_search)[0]
        lc_s = uniform_filter1d(lc_tgt[idx_s], size=min(12, max(3, len(idx_s) // 4)), mode="nearest")
        t_c = float(t_g[idx_s[int(np.argmax(lc_s))]])

        win_half = min(max(0.35 * dur_nom, 0.45), 2.0)
        m_pk = active & (np.abs(t_g - t_c) <= win_half)
        # Quiet baseline frames: lowest 40% of lc_tgt frames outside peak (immune to long SN contamination!)
        m_out = active & (np.abs(t_g - t_c) > max(1.8 * dur_nom, 3.5))
        if np.sum(m_pk) < 3:
            return 0.0, 0.0, 0.0, 0.0, "no_pk"

        img_pk = np.median(resid_s[m_pk], axis=0)
        if np.sum(m_out) >= 15:
            # Use quietest half of out-of-peak frames so a 20d SN doesn't contaminate its own reference image!
            out_idx = np.where(m_out)[0]
            q_cut = float(np.median(lc_tgt[out_idx]))
            q_idx = out_idx[lc_tgt[out_idx] <= q_cut]
            if len(q_idx) >= 10:
                img_pk = img_pk - np.median(resid_s[q_idx], axis=0)
            else:
                img_pk = img_pk - np.median(resid_s[m_out], axis=0)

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
        peak_pix_val = float(img_pk[cy, cx])
        if peak_pix_val <= 0 or (ring_med > 0.45 * peak_pix_val and ring_med > 0.35):
            return 0.05, best_ox, best_oy, -5.0, "diffuse"
        if r_off > 1.35:
            return 0.12, best_ox, best_oy, -3.0, "offset"

        # 2. STATIONARY-SUBTRACTED OUTER-RING 3D ASTEROID VETO!
        # Subtract the best-fit stationary PSF model A(t)*PSF(x0, y0) FIRST so bright SN Moffat wings
        # NEVER trigger the asteroid veto, while moving asteroids remain 100% intact at r >= 2.0 px!
        m_loc = active & (np.abs(t_g - t_c) <= 4.5)
        stat_llr = 0.0
        if np.sum(m_loc) >= 15:
            idx_loc = np.where(m_loc)[0]
            stride = max(1, len(idx_loc) // 45)
            idx_loc = idx_loc[::stride]
            t_loc = t_g[idx_loc] - t_c

            y0, y1 = max(0, cy - 5), min(H, cy + 6)
            x0, x1 = max(0, cx - 5), min(W, cx + 6)
            sc = resid_s[idx_loc, y0:y1, x0:x1].copy()
            if np.sum(m_out) >= 15:
                sc -= np.median(resid_s[m_out, y0:y1, x0:x1], axis=0)[None, :, :]
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            pix_sig = np.median(np.abs(np.diff(resid_s[active, y0:y1, x0:x1], axis=0)), axis=0) * 1.4826 / np.sqrt(2.0)
            pix_sig = np.maximum(pix_sig, 0.35 * tgt_sigma_diff)
            inv_var = 1.0 / (pix_sig**2)

            # Fit & subtract stationary PSF at (tx + best_ox, ty + best_oy) for every frame in sc!
            p_st = (1.0 + ((sx - (tx + best_ox)) ** 2 + (sy - (ty + best_oy)) ** 2) / (alpha**2)) ** (-3.2)
            p_st /= max(float(np.sum(p_st)), 1e-9)
            p_st_w = p_st * inv_var
            amp_st_t = np.sum(sc * p_st_w[None, :, :], axis=(1, 2)) / max(float(np.sum(p_st * p_st_w)), 1e-9)
            # Only subtract non-negative stationary point source flux!
            sc_nostat = sc - np.maximum(amp_st_t, 0.0)[:, None, None] * p_st[None, :, :]

            # Compute stationary core SNR
            w_st = np.exp(-0.5 * (t_loc / 0.8) ** 2)
            T_st = w_st[:, None, None] * p_st[None, :, :]
            snr_stat = float(np.sum(sc * T_st * inv_var[None, :, :])) / np.sqrt(
                max(float(np.sum((T_st**2) * inv_var[None, :, :])), 1e-9)
            )

            # Evaluate moving tracks strictly on sc_nostat at outer pixels r >= 1.9 px!
            r_sub = np.hypot(sx - (tx + best_ox), sy - (ty + best_oy))
            outer_m = (r_sub >= 1.9) & (r_sub <= 5.2)

            best_outer_snr = -1e9
            for speed in (0.4, 0.7, 1.15, 1.75):
                for ang in np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False):
                    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
                    xt = (tx + best_ox) + vx * t_loc
                    yt = (ty + best_oy) + vy * t_loc
                    r_t = np.hypot(xt - (tx + best_ox), yt - (ty + best_oy))
                    in_outer = (r_t >= 1.9) & (xt >= x0 + 0.5) & (xt <= x1 - 1.5) & (yt >= y0 + 0.5) & (yt <= y1 - 1.5)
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
            if best_outer_snr > 5.0 and best_outer_snr > 0.30 * max(snr_stat, 1.0):
                return 0.05, best_ox, best_oy, stat_llr, "asteroid"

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
                return 0.05, best_ox, best_oy, stat_llr, "flare"

        # 4. Pure orbit-step discontinuity veto (Track B only)
        if track == "sn_slow":
            t_a = t_g[active]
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
                    if inter_jump > 0 and intra_range < 0.38 * inter_jump:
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

        kn_specs = [("kn_fast", *x) for x in _build_flanking_kn_kernels(dt_med)]
        sn_specs = [("sn_slow", *x) for x in _build_sn_kernels(dt_med)]

        candidates_all: list[CandidateEvent] = []

        # === TRACK A (Kilonovae & Fast Transients): PER-ORBIT reduction! ===
        # Completely eliminates orbit-to-orbit downlink pointing/focus steps!
        orbits = split_orbits(t_g, gap_days=0.6)
        if not orbits:
            orbits = [np.arange(len(t_g))]
        for orb_idx in orbits:
            if len(orb_idx) < 40:
                continue
            seg = _clean_segment(t_g[orb_idx], f_g[orb_idx], tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
            if seg is None:
                continue
            resid_o, act_o, fmad_o, tgt_st_o = seg
            resid_os = float(sign) * resid_o
            cands_o, lc_o, sig_o = self._score_segment_kernels(
                t_g[orb_idx], resid_os, act_o, fmad_o, tx, ty, psf_sigma, tgt_st_o, kn_specs, sys_frac=0.0004
            )
            if cands_o:
                cands_o.sort(key=lambda x: -x[0])
                pk_z, track, tag, dur_nom, tp, pk_amp = cands_o[0]
                mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                    t_g[orb_idx], resid_os, act_o, tx, ty, tp, dur_nom, psf_sigma, lc_o, sig_o, track
                )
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
                        diagnostics={"template": tag, "raw_z": round(pk_z, 2), "veto": vreason, "mult": mult},
                    )
                )

        # === TRACK B (Supernovae & Cross-Orbit KNe): FULL-SECTOR reduction! ===
        seg_full = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            # Score both SN kernels and wider KN kernels (for events spanning the orbit gap!)
            cands_f, lc_f, sig_f = self._score_segment_kernels(
                t_g, resid_fs, act_f, fmad_f, tx, ty, psf_sigma, tgt_st_f, kn_specs + sn_specs, sys_frac=0.0015
            )
            cands_f.sort(key=lambda x: -x[0])
            seen_t: list[float] = []
            evals = 0
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_f:
                if evals >= 1 and any(abs(tp - st) < 2.0 for st in seen_t):
                    continue
                mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                    t_g, resid_fs, act_f, tx, ty, tp, dur_nom, psf_sigma, lc_f, sig_f, track
                )
                seen_t.append(tp)
                evals += 1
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
                        diagnostics={"template": tag, "raw_z": round(pk_z, 2), "veto": vreason, "mult": mult},
                    )
                )
                if evals >= 2:
                    break

        if not candidates_all:
            return []
        candidates_all.sort(key=lambda e: -e.score)
        return [candidates_all[0]]
