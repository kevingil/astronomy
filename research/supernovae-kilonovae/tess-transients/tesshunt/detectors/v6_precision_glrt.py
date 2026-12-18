"""v6_precision_glrt: Dual-orbit GLRT with fixed physics vetoes:
  1. Track A (KNe / fast transients): per-orbit reduction (zero downlink step noise!)
     + drift-orthogonal flanking matched filters + FFT Bartlett red-noise variance.
  2. Track B (Supernovae / slow transients): full-sector differential PLD + rise/plateau/decay
     kernels + intra-orbit continuity check (orbit-step veto).
  3. U-shape / Multi-Cycle Variable-Star Veto (kills oscillatory stars like GAL_G1513_S20
     WITHOUT killing monotonic rising/decaying SNe like SN2018fub or SN2021soe!).
  4. Moving-Track vs Stationary-Halo 3D Asteroid Veto (only fires on transient-duration
     core crossings where a moving outer track beats a stationary PSF halo!).
  5. Short M-dwarf flare persistence veto & 2D ePSF monopole centroid check.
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
from .v5_dual_orbit_glrt import _clean_segment, _fast_fft_autocorr


class PrecisionGlrtDetectorV6:
    name = "v6_precision_glrt"
    version = "6.0"

    def __init__(self, n_svd: int = 8, ridge: float = 20.0):
        self.n_svd = n_svd
        self.ridge = ridge

    def _clean_cube(self, cube: CutoutCube):
        """Exposed for vetting plots and VRAENN ensemble."""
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
        full_lc_for_var: np.ndarray | None = None,
    ) -> tuple[float, float, float, float, str]:
        T, H, W = resid_s.shape
        cx, cy = int(round(tx)), int(round(ty))

        # 0. U-Shape / Multi-Cycle Variable Star Veto (NEVER kills monotonic SNe or single-peak KNe!)
        # A real variable star (e.g. Mira GAL_G1513_S20: +800 -> -650 -> +488) has a deep trough
        # strictly BETWEEN two large peaks (> 50% of full range on BOTH sides of the minimum)!
        y_var = full_lc_for_var if full_lc_for_var is not None else lc_tgt[active]
        if len(y_var) >= 50:
            sm_win = min(40, max(9, len(y_var) // 16))
            y_sm = uniform_filter1d(y_var, size=sm_win, mode="nearest")
            ymin = float(np.min(y_sm))
            ymax = float(np.max(y_sm))
            rng_tot = ymax - ymin
            if rng_tot > 6.0 * tgt_sigma_diff:
                i_min = int(np.argmin(y_sm))
                # Check if there is a large peak BOTH before i_min AND after i_min (U-shape / oscillation!)
                if i_min >= 10 and i_min <= len(y_sm) - 11:
                    hi_left = float(np.max(y_sm[:i_min])) - ymin
                    hi_right = float(np.max(y_sm[i_min + 1 :])) - ymin
                    if hi_left > 0.50 * rng_tot and hi_right > 0.50 * rng_tot:
                        return 0.05, 0.0, 0.0, -5.0, "var_ushape"
                # Also check rapid multi-cycle periodicity (>= 4 prominent zero crossings of midpoint)
                mid = 0.5 * (ymax + ymin)
                hi_band = y_sm > (mid + 0.22 * rng_tot)
                lo_band = y_sm < (mid - 0.22 * rng_tot)
                # Count transitions between hi_band and lo_band
                state = 0
                swings = 0
                for h_b, l_b in zip(hi_band, lo_band):
                    if h_b and state != 1:
                        if state == -1:
                            swings += 1
                        state = 1
                    elif l_b and state != -1:
                        if state == 1:
                            swings += 1
                        state = -1
                if swings >= 3:
                    return 0.05, 0.0, 0.0, -5.0, "var_periodic"

        # Refine exact local peak time t_c
        m_search = active & (np.abs(t_g - t_peak) <= max(dur_nom, 2.0))
        if np.sum(m_search) < 5:
            return 0.0, 0.0, 0.0, 0.0, "no_data"
        idx_s = np.where(m_search)[0]
        lc_s = uniform_filter1d(lc_tgt[idx_s], size=min(12, max(3, len(idx_s) // 4)), mode="nearest")
        t_c = float(t_g[idx_s[int(np.argmax(lc_s))]])

        win_half = min(max(0.35 * dur_nom, 0.45), 2.0)
        m_pk = active & (np.abs(t_g - t_c) <= win_half)
        m_out = active & (np.abs(t_g - t_c) > max(1.8 * dur_nom, 3.5))
        if np.sum(m_pk) < 3:
            return 0.0, 0.0, 0.0, 0.0, "no_pk"

        img_pk = np.median(resid_s[m_pk], axis=0)
        if np.sum(m_out) >= 15:
            out_idx = np.where(m_out)[0]
            q_cut = float(np.median(lc_tgt[out_idx]))
            q_idx = out_idx[lc_tgt[out_idx] <= q_cut]
            img_pk = img_pk - np.median(resid_s[q_idx if len(q_idx) >= 10 else out_idx], axis=0)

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

        # 2. Moving-Track vs Stationary-Halo 3D Asteroid Veto!
        # First check if core is even short-lived enough to be a crossing asteroid!
        # A real SN stays bright (> 40% of peak) at >= 3.0d before or after t_c; an asteroid moving >= 0.35 px/d
        # has ALREADY left the central pixel by |dt| = 3.0d!
        m_pre3 = active & (t_g >= t_c - 5.5) & (t_g <= t_c - 2.5)
        m_post3 = active & (t_g >= t_c + 2.5) & (t_g <= t_c + 5.5)
        m_far_q = active & (np.abs(t_g - t_c) > 5.0)
        q_base = float(np.percentile(lc_tgt[active], 25))
        f_pk_loc = float(np.median(lc_tgt[m_pk])) - q_base
        f_pre3 = (float(np.median(lc_tgt[m_pre3])) - q_base) if np.sum(m_pre3) >= 4 else 0.0
        f_post3 = (float(np.median(lc_tgt[m_post3])) - q_base) if np.sum(m_post3) >= 4 else 0.0
        is_long_lived_sn = (f_pk_loc > 0) and (max(f_pre3, f_post3) > 0.42 * f_pk_loc)

        m_loc = active & (np.abs(t_g - t_c) <= 4.5)
        stat_llr = 0.0
        if (not is_long_lived_sn) and np.sum(m_loc) >= 15:
            idx_loc = np.where(m_loc)[0]
            stride = max(1, len(idx_loc) // 40)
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

            p_st = (1.0 + ((sx - (tx + best_ox)) ** 2 + (sy - (ty + best_oy)) ** 2) / (alpha**2)) ** (-3.2)
            p_st /= max(float(np.sum(p_st)), 1e-9)
            p_st_w = p_st * inv_var
            amp_st_t = np.sum(sc * p_st_w[None, :, :], axis=(1, 2)) / max(float(np.sum(p_st * p_st_w)), 1e-9)
            sc_nostat = sc - np.maximum(amp_st_t, 0.0)[:, None, None] * p_st[None, :, :]

            w_st = np.exp(-0.5 * (t_loc / 0.8) ** 2)
            T_st = w_st[:, None, None] * p_st[None, :, :]
            snr_stat = float(np.sum(sc * T_st * inv_var[None, :, :])) / np.sqrt(
                max(float(np.sum((T_st**2) * inv_var[None, :, :])), 1e-9)
            )

            # Outer ring r >= 2.1 px (completely outside stationary PSF halo!)
            r_sub = np.hypot(sx - (tx + best_ox), sy - (ty + best_oy))
            outer_m = (r_sub >= 2.1) & (r_sub <= 5.2)

            # Compare moving track against time-averaged outer-ring halo to avoid static PSF-mismatch false kills!
            outer_time_med = np.median(sc_nostat, axis=0)
            sc_move = sc_nostat - outer_time_med[None, :, :]

            best_outer_snr = -1e9
            for speed in (0.4, 0.7, 1.15, 1.75):
                for ang in np.linspace(0.0, 2.0 * np.pi, 14, endpoint=False):
                    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
                    xt = (tx + best_ox) + vx * t_loc
                    yt = (ty + best_oy) + vy * t_loc
                    r_t = np.hypot(xt - (tx + best_ox), yt - (ty + best_oy))
                    in_outer = (r_t >= 2.1) & (xt >= x0 + 0.5) & (xt <= x1 - 1.5) & (yt >= y0 + 0.5) & (yt <= y1 - 1.5)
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
                    snr_out = float(np.sum(sc_move[in_outer] * pm * inv_var[None, :, :])) / np.sqrt(denom)
                    if snr_out > best_outer_snr:
                        best_outer_snr = snr_out

            stat_llr = float(snr_stat - best_outer_snr)
            if best_outer_snr > 5.0 and best_outer_snr > 0.30 * max(snr_stat, 1.0):
                return 0.05, best_ox, best_oy, stat_llr, "asteroid"

        # 3. Short M-dwarf Flare Duration Veto
        m_core = active & (np.abs(t_g - t_c) <= 0.18)
        m_wing = active & (np.abs(t_g - t_c) >= 0.35) & (np.abs(t_g - t_c) <= 2.2)
        if np.sum(m_core) >= 2 and np.sum(m_wing) >= 6:
            base_far = float(np.median(lc_tgt[m_far_q])) if np.sum(m_far_q) >= 15 else float(np.median(lc_tgt[active]))
            f_core = float(np.median(lc_tgt[m_core])) - base_far
            f_wing_hi = float(np.percentile(lc_tgt[m_wing], 75)) - base_far
            f_wing_med = float(np.median(lc_tgt[m_wing])) - base_far
            if f_core > 3.0 * tgt_sigma_diff and f_wing_med < 0.12 * f_core and f_wing_hi < 0.25 * f_core:
                return 0.05, best_ox, best_oy, stat_llr, "flare"

        # 4. Pure orbit-step discontinuity veto (Track B only)
        if track == "sn_slow":
            t_a = t_g[active]
            y_a = lc_tgt[active]
            gaps = np.where(np.diff(t_a) > 0.6)[0]
            if len(gaps) > 0:
                parts = [p for p in np.split(np.arange(len(t_a)), gaps + 1) if len(p) >= 20]
                if len(parts) >= 2:
                    orb_idx = int(np.argmin([min(abs(t_a[p[0]] - t_c), abs(t_a[p[-1]] - t_c)) for p in parts]))
                    p = parts[orb_idx]
                    y_orb = uniform_filter1d(y_a[p], size=min(24, max(5, len(p) // 6)), mode="nearest")
                    intra_range = float(np.percentile(y_orb, 92) - np.percentile(y_orb, 10))
                    meds = [float(np.median(y_a[q])) for q in parts]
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

        # Compute full-sector reduction first (also supplies full LC for U-shape variable-star check!)
        seg_full = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        full_lc_act = None
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment_kernels(
                t_g, resid_fs, act_f, fmad_f, tx, ty, psf_sigma, tgt_st_f, kn_specs + sn_specs, sys_frac=0.0012
            )
            full_lc_act = lc_f[act_f]
            cands_f.sort(key=lambda x: -x[0])
            seen_t: list[float] = []
            evals = 0
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_f:
                if evals >= 1 and any(abs(tp - st) < 2.0 for st in seen_t):
                    continue
                mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                    t_g, resid_fs, act_f, tx, ty, tp, dur_nom, psf_sigma, lc_f, sig_f, track, full_lc_for_var=full_lc_act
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

        # Track A (KNe / fast bursts): Per-orbit reduction (zero downlink-step noise!)
        orbits = split_orbits(t_g, gap_days=0.6)
        if len(orbits) >= 2:
            for orb_idx in orbits:
                if len(orb_idx) < 40:
                    continue
                seg = _clean_segment(t_g[orb_idx], f_g[orb_idx], tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
                if seg is None:
                    continue
                resid_o, act_o, fmad_o, tgt_st_o = seg
                resid_os = float(sign) * resid_o
                cands_o, lc_o, sig_o = self._score_segment_kernels(
                    t_g[orb_idx], resid_os, act_o, fmad_o, tx, ty, psf_sigma, tgt_st_o, kn_specs, sys_frac=0.0003
                )
                if cands_o:
                    cands_o.sort(key=lambda x: -x[0])
                    pk_z, track, tag, dur_nom, tp, pk_amp = cands_o[0]
                    mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                        t_g[orb_idx],
                        resid_os,
                        act_o,
                        tx,
                        ty,
                        tp,
                        dur_nom,
                        psf_sigma,
                        lc_o,
                        sig_o,
                        track,
                        full_lc_for_var=full_lc_act,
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

        if not candidates_all:
            return []
        candidates_all.sort(key=lambda e: -e.score)
        return [candidates_all[0]]
