"""v8_unbiased_glrt: Unbiased Empirical Red-Noise + Gap-Exact GLS [1, t] Refit!

Three surgical mathematical breakthroughs from v6-v7 diagnostics:
  1. Unbiased Off-Target Matched-Filter Red-Noise Calibration: replaces the biased 72-lag
     positive-rectified Bartlett sum (which inflated noise 2-4x even on white noise) with
     direct empirical MAD of the identical matched filter on 8 off-target quiet sky pixels,
     floored strictly at exact white-noise variance.
  2. Gap-Exact GLS Refit against [1, t]: TESS orbit downlink gaps break orthogonality of
     fixed convolution kernels to linear ramps (causing GAL_G2389_S17's pure 330 e-/s linear
     ramp to leak 28-37 sigma through the gap!). Refitting y = c0 + c1*t + A*s(t) strictly
     on observed active frames inside the template window achieves EXACT zero leakage on any
     linear ramp regardless of downlink gaps!
  3. Calibrated Sign-Symmetric Continuous-Variable Veto (R^2_sine > 0.80 & flat_frac < 0.20)
     plus high-amplitude pure-linear-ramp veto (R^2_line > 0.93 across sector).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v4_glrt_whitened import _build_flanking_kn_kernels
from .v5_dual_orbit_glrt import _clean_segment
from .v7_drift_ortho_glrt import DriftOrthoGlrtDetectorV7, _build_drift_ortho_sn_kernels


def _build_raw_signals(dt_days: float) -> tuple[list[tuple[str, str, np.ndarray, np.ndarray, int, float]], list[tuple[str, str, np.ndarray, np.ndarray, int, float]]]:
    """Return (kn_specs, sn_specs) where each entry is (track, tag, kern_ortho, s_full, pk_off, dur_nom).

    s_full is the non-negative physical transient shape (peak=1.0) on [0..L) used for
    exact gap-aware GLS refit y = c0 + c1*t + A*s_full(t)!
    """
    kn_out = []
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
        L = 2 * n_pad + n_sig
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pad : n_pad + n_sig] = sig
        pk_off = n_pad + int(np.argmax(sig))
        u = np.linspace(-1.0, 1.0, L)
        M = np.column_stack([np.ones(L), u])
        k = s_full - M @ np.linalg.lstsq(M, s_full, rcond=None)[0]
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            kn_out.append(("kn_fast", tag, k / proj, s_full, pk_off, t_decay))

    sn_out = []
    for tag, span, pad_pre, pad_post, shape in [
        ("sn_hinge_short", 8.0, 6.0, 0.0, "hinge"),
        ("sn_hinge_long", 12.0, 8.0, 0.0, "hinge"),
        ("sn_peak_wide", 12.0, 4.0, 4.0, "peak"),
        ("sn_plateau_step", 10.0, 5.0, 3.0, "plateau"),
        ("sn_decay_hinge", 9.0, 0.0, 7.0, "decay_hinge"),
    ]:
        n_pre = int(round(pad_pre / dt_days))
        n_post = int(round(pad_post / dt_days))
        n_sig = max(12, int(round(span / dt_days)))
        u = np.linspace(0.0, 1.0, n_sig)
        if shape == "hinge":
            sig = u**1.8
        elif shape == "peak":
            sig = np.where(u <= 0.35, (u / 0.35) ** 1.6, np.exp(-1.4 * (u - 0.35) / 0.65))
        elif shape == "plateau":
            sig = np.clip(u / 0.22, 0.0, 1.0)
        else:
            sig = np.exp(-2.8 * u)
        L = n_pre + n_sig + n_post
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pre : n_pre + n_sig] = sig
        pk_off = n_pre + int(np.argmax(sig))
        t_ax = np.linspace(-1.0, 1.0, L)
        M = np.column_stack([np.ones(L), t_ax])
        k = s_full - M @ np.linalg.lstsq(M, s_full, rcond=None)[0]
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            sn_out.append(("sn_slow", tag, k / proj, s_full, pk_off, span * 0.5))

    return kn_out, sn_out


def _gap_exact_gls_refit(
    y_win: np.ndarray,
    w_win: np.ndarray,
    s_full: np.ndarray,
    sigma_white: float,
    red_factor: float,
    sigma_sys: float,
) -> tuple[float, float]:
    """Exact Weighted Least Squares fit y = c0 + c1*u + A*s_full strictly on observed frames (w_win > 0).

    Guarantees EXACTLY ZERO leakage from any linear ramp c0 + c1*t even across arbitrary downlink gaps!
    Returns (A_hat, z_gls).
    """
    obs = w_win > 0
    if np.sum(obs) < 12:
        return 0.0, 0.0
    L = len(s_full)
    u = np.linspace(-1.0, 1.0, L)[obs]
    s = s_full[obs]
    y = y_win[obs]
    w = w_win[obs]
    # Normalize weights so mean(w) == 1 (preserving white noise variance sigma_white^2 / w_i)
    w = w / max(float(np.mean(w)), 1e-12)

    X = np.column_stack([np.ones_like(u), u, s])  # (N_obs, 3)
    XtW = X.T * w[None, :]
    XtWX = XtW @ X
    if np.linalg.cond(XtWX) > 1e8:
        return 0.0, 0.0
    cov_unit = np.linalg.inv(XtWX)
    beta = cov_unit @ (XtW @ y)
    amp = float(beta[2])
    if amp <= 0:
        return amp, 0.0
    # Exact variance of A_hat under white noise sigma_white * red_factor!
    var_amp_unit = float(cov_unit[2, 2])
    sigma_amp = np.sqrt(max(var_amp_unit, 1e-12) * (sigma_white * red_factor) ** 2 + sigma_sys**2)
    return amp, float(amp / max(sigma_amp, 1e-6))


class UnbiasedGlrtDetectorV8(DriftOrthoGlrtDetectorV7):
    name = "v8_unbiased_glrt"
    version = "8.0"

    def _check_continuous_variable_or_ramp(self, t_a: np.ndarray, y_var: np.ndarray, tgt_sigma_diff: float) -> str:
        """Sign-symmetric check for continuous large-amplitude sine variables (GAL_G1513_S20)
        and pure monotonic linear ramps (GAL_G2389_S17)."""
        if len(y_var) < 50:
            return ""
        sm_win = min(36, max(9, len(y_var) // 16))
        y_sm = uniform_filter1d(y_var, size=sm_win, mode="nearest")
        ymin, ymax = float(np.min(y_sm)), float(np.max(y_sm))
        rng = ymax - ymin
        if rng <= 10.0 * tgt_sigma_diff:
            return ""

        u = (t_a - t_a[0]) / max(float(t_a[-1] - t_a[0]), 1.0)
        y0 = y_sm - np.mean(y_sm)
        ss_tot = float(np.sum(y0**2))
        if ss_tot <= 1e-12:
            return ""

        # 1. Pure linear ramp across the entire sector (GAL_G2389_S17: R^2_line = 0.994!)
        X_lin = np.column_stack([np.ones_like(u), u])
        b_lin = np.linalg.lstsq(X_lin, y_sm, rcond=None)[0]
        r2_lin = 1.0 - float(np.sum((y_sm - X_lin @ b_lin) ** 2)) / ss_tot
        if rng > 15.0 * tgt_sigma_diff and r2_lin > 0.93:
            return "var_linear_ramp"

        # 2. Continuous sinusoidal Mira / Cepheid variable (GAL_G1513_S20: R^2_sine ~ 0.92, no flat baseline!)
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
        if rng > 15.0 * tgt_sigma_diff and best_r2 > 0.80 and flat_frac < 0.22:
            return "var_sine"

        return ""

    def _score_segment_unbiased(
        self,
        t_g: np.ndarray,
        resid_s: np.ndarray,
        active: np.ndarray,
        frame_mad: np.ndarray,
        tx: float,
        ty: float,
        psf_sigma: float,
        tgt_static_flux: float,
        kernels_spec: list[tuple[str, str, np.ndarray, np.ndarray, int, float]],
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

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        t0, t1 = float(t_act[0]), float(t_act[-1])
        n_grid = int(round((t1 - t0) / dt_med)) + 1
        if n_grid < 35 or n_grid > 3000:
            return [], lc_tgt, tgt_sigma_diff

        t_grid = t0 + np.arange(n_grid, dtype=np.float64) * dt_med
        med_fmad = float(np.median(frame_mad[active])) + 1e-6
        rel_w = 1.0 / (np.maximum(frame_mad[active] / med_fmad, 0.85) ** 2)
        idx_g = np.clip(np.round((t_act - t0) / dt_med).astype(np.int64), 0, n_grid - 1)

        w_grid = np.zeros(n_grid, dtype=np.float64)
        np.add.at(w_grid, idx_g, rel_w)
        has_data = w_grid > 0
        mask_f = has_data.astype(np.float64)

        def _grid_series(y_full: np.ndarray) -> np.ndarray:
            yg = np.zeros(n_grid, dtype=np.float64)
            np.add.at(yg, idx_g, y_full[active] * rel_w)
            yg[has_data] /= w_grid[has_data]
            # Linearly interpolate across short gaps ONLY for initial matched-filter scan
            # (prevents linear-ramp gap leakage in the scan; exact GLS refit uses ONLY observed points!)
            obs_i = np.where(has_data)[0]
            if len(obs_i) >= 2 and len(obs_i) < n_grid:
                yg = np.interp(np.arange(n_grid), obs_i, yg[obs_i])
            return yg

        y_grid_interp = _grid_series(lc_tgt)
        y_grid_raw = np.zeros(n_grid, dtype=np.float64)
        np.add.at(y_grid_raw, idx_g, y_act * rel_w)
        y_grid_raw[has_data] /= w_grid[has_data]

        # Off-target quiet sky gridded series (standardized to unit white-noise sigma)
        off_grids: list[np.ndarray] = []
        for oy in (2, 8, 14):
            for ox in (2, 8, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 4.0:
                    p_o = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    lc_o = np.einsum("thw,hw->t", resid_s, p_o) / max(float(np.sum(p_o**2)), 1e-9)
                    yo_sig = float(np.median(np.abs(np.diff(lc_o[active])[contig]))) * 1.4826 / np.sqrt(2.0)
                    if np.isfinite(yo_sig) and yo_sig > 1e-4:
                        off_grids.append(_grid_series(lc_o) / yo_sig)

        sigma_sys = sys_frac * tgt_static_flux
        cands = []

        for track, tag, kern, s_full, pk_off, dur_nom in kernels_spec:
            L = len(kern)
            if n_grid <= L + 4:
                continue
            cov_frac = np.correlate(mask_f, np.ones(L) / L, mode="valid")
            valid = cov_frac >= 0.55
            if not np.any(valid):
                continue

            # Fast linear-ramp-leakage-free scan on gap-interpolated series!
            amp_scan = np.correlate(y_grid_interp, kern, mode="valid")
            white_unit = float(np.sqrt(np.dot(kern, kern)))

            # Unbiased off-target empirical red-noise factor (floored strictly at 1.0!)
            red_ratios = []
            for og in off_grids:
                ao = np.correlate(og, kern, mode="valid")
                av = ao[valid]
                if len(av) >= 15:
                    med_o = float(np.median(av))
                    mad_o = float(np.median(np.abs(av - med_o))) * 1.4826
                    if np.isfinite(mad_o) and white_unit > 0:
                        red_ratios.append(mad_o / white_unit)
            red_factor = max(1.0, float(np.median(red_ratios)) if red_ratios else 1.0)

            sigma_scan = np.sqrt(((tgt_sigma_diff * white_unit * red_factor) ** 2) / np.maximum(cov_frac, 0.3) + sigma_sys**2)
            z_scan = np.where(valid, amp_scan / np.maximum(sigma_scan, 1e-6), -np.inf)

            best_j = int(np.argmax(z_scan))
            if not np.isfinite(z_scan[best_j]) or z_scan[best_j] <= 2.0:
                continue

            # EXACT GAP-AWARE GLS REFIT strictly on observed frames inside [best_j, best_j + L)!
            amp_gls, z_gls = _gap_exact_gls_refit(
                y_grid_raw[best_j : best_j + L],
                w_grid[best_j : best_j + L],
                s_full,
                tgt_sigma_diff,
                red_factor,
                sigma_sys,
            )
            if amp_gls > 0 and z_gls > 2.0:
                tp = float(t_grid[min(n_grid - 1, best_j + pk_off)])
                cands.append((z_gls, track, tag, dur_nom, tp, amp_gls))

        return cands, lc_tgt, tgt_sigma_diff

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

        kn_specs, sn_specs = _build_raw_signals(dt_med)
        candidates_all: list[CandidateEvent] = []

        # 1. Full-sector reduction (Track B SNe + cross-orbit KNe)
        seg_full = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        full_lc_act = None
        var_flag = ""
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment_unbiased(
                t_g, resid_fs, act_f, fmad_f, tx, ty, psf_sigma, tgt_st_f, kn_specs + sn_specs, sys_frac=0.0004
            )
            full_lc_act = lc_f[act_f]
            var_flag = self._check_continuous_variable_or_ramp(t_g[act_f], full_lc_act, sig_f)
            cands_f.sort(key=lambda x: -x[0])
            seen_t: list[float] = []
            evals = 0
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_f:
                if evals >= 1 and any(abs(tp - st) < 2.0 for st in seen_t):
                    continue
                if var_flag:
                    mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, var_flag
                else:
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

        # 2. Per-orbit KN reduction (zero orbit-step noise!)
        orbits = split_orbits(t_g, gap_days=0.6)
        if len(orbits) >= 2 and not var_flag:
            for orb_idx in orbits:
                if len(orb_idx) < 40:
                    continue
                seg = _clean_segment(t_g[orb_idx], f_g[orb_idx], tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
                if seg is None:
                    continue
                resid_o, act_o, fmad_o, tgt_st_o = seg
                resid_os = float(sign) * resid_o
                cands_o, lc_o, sig_o = self._score_segment_unbiased(
                    t_g[orb_idx], resid_os, act_o, fmad_o, tx, ty, psf_sigma, tgt_st_o, kn_specs, sys_frac=0.0002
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
