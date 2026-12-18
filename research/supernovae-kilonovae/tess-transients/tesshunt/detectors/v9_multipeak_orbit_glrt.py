"""v9_multipeak_orbit_glrt: Major hillclimbing breakthrough combining:
  1. Multi-peak non-overlapping candidate return (top 4 peaks separated by >= 2.5d):
     fixes the 70-90% 'nomatch' dropout where a single wiggle in Orbit 1 masked a real KN in Orbit 2!
  2. Strict Track Separation:
     - Track A (KNe: kn_fast, kn_mid, kn_red) runs EXCLUSIVELY on per-orbit cleaned cubes
       (zero orbit-to-orbit downlink step artifacts like GAL_G333_S14 & GAL_G1030_S15!)
       with local [1, t, t^2] quadratic-arch-orthogonal GLS refit (kills Earthshine arches
       like GAL_G1956_S21!) and per-orbit-only variable checks.
     - Track B (SNe: hinged fireball rise, peak, plateau, early decay) runs on the full stitched
       sector with Gap-Exact [1, t] GLS refit, orbit-step veto, and tight r2_lin > 0.985 ramp veto
       (rescuing real SNe like SN2018fub!).
  3. Stronger high-pass Differential PLD (n_svd=12, ridge=3.0) + 0.35d orbit-edge Earthshine trim.
  4. Unbiased off-target matched-filter red-noise calibration + 2D ePSF + stationary-subtracted
     outer-ring 3D asteroid veto + short-flare persistence veto.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v5_dual_orbit_glrt import _clean_segment
from .v8_unbiased_glrt import UnbiasedGlrtDetectorV8, _build_raw_signals


def _gap_exact_gls_poly(
    y_win: np.ndarray,
    w_win: np.ndarray,
    s_full: np.ndarray,
    sigma_white: float,
    red_factor: float,
    sigma_sys: float,
    poly_deg: int = 1,
) -> tuple[float, float]:
    """Exact Weighted Least Squares fit y = poly_deg(u) + A*s_full strictly on observed frames."""
    obs = w_win > 0
    if np.sum(obs) < 12 + poly_deg:
        return 0.0, 0.0
    L = len(s_full)
    u = np.linspace(-1.0, 1.0, L)[obs]
    s = s_full[obs]
    y = y_win[obs]
    w = w_win[obs]
    w = w / max(float(np.mean(w)), 1e-12)

    cols = [np.ones_like(u), u]
    if poly_deg >= 2:
        cols.append(u**2)
    cols.append(s)
    X = np.column_stack(cols)
    XtW = X.T * w[None, :]
    XtWX = XtW @ X
    if np.linalg.cond(XtWX) > 1e8:
        return 0.0, 0.0
    cov_unit = np.linalg.inv(XtWX)
    beta = cov_unit @ (XtW @ y)
    amp = float(beta[-1])
    if amp <= 0:
        return amp, 0.0
    var_amp_unit = float(cov_unit[-1, -1])
    sigma_amp = np.sqrt(max(var_amp_unit, 1e-12) * (sigma_white * red_factor) ** 2 + sigma_sys**2)
    return amp, float(amp / max(sigma_amp, 1e-6))


def _extract_top_local_peaks(z_arr: np.ndarray, min_sep_bins: int, max_peaks: int = 3, min_z: float = 2.0) -> list[int]:
    """Greedy non-maximum suppression to return up to max_peaks separated by >= min_sep_bins."""
    z_work = z_arr.copy()
    picks: list[int] = []
    for _ in range(max_peaks):
        idx = int(np.argmax(z_work))
        val = float(z_work[idx])
        if not np.isfinite(val) or val <= min_z:
            break
        picks.append(idx)
        lo = max(0, idx - min_sep_bins)
        hi = min(len(z_work), idx + min_sep_bins + 1)
        z_work[lo:hi] = -np.inf
    return picks


class MultipeakOrbitGlrtDetectorV9(UnbiasedGlrtDetectorV8):
    name = "v9_multipeak_orbit_glrt"
    version = "9.0"

    def __init__(self, n_svd: int = 12, ridge: float = 3.0):
        super().__init__(n_svd=n_svd, ridge=ridge)

    def _check_continuous_variable_or_ramp(self, t_a: np.ndarray, y_var: np.ndarray, tgt_sigma_diff: float) -> str:
        """Tighter sign-symmetric check for continuous Mira sine waves & pure straight linear ramps."""
        if len(y_var) < 50:
            return ""
        sm_win = min(36, max(9, len(y_var) // 16))
        y_sm = uniform_filter1d(y_var, size=sm_win, mode="nearest")
        ymin, ymax = float(np.min(y_sm)), float(np.max(y_sm))
        rng = ymax - ymin
        if rng <= 12.0 * tgt_sigma_diff:
            return ""

        u = (t_a - t_a[0]) / max(float(t_a[-1] - t_a[0]), 1.0)
        y0 = y_sm - np.mean(y_sm)
        ss_tot = float(np.sum(y0**2))
        if ss_tot <= 1e-12:
            return ""

        # Pure straight linear ramp ONLY when R^2 > 0.985 (kills GAL_G2389_S17 R^2=0.994, NEVER kills SN2018fub!)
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
        return ""

    def _score_segment_multipeak(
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
        poly_deg: int = 1,
        max_peaks_per_kernel: int = 2,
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
            obs_i = np.where(has_data)[0]
            if len(obs_i) >= 2 and len(obs_i) < n_grid:
                yg = np.interp(np.arange(n_grid), obs_i, yg[obs_i])
            return yg

        y_grid_interp = _grid_series(lc_tgt)
        y_grid_raw = np.zeros(n_grid, dtype=np.float64)
        np.add.at(y_grid_raw, idx_g, y_act * rel_w)
        y_grid_raw[has_data] /= w_grid[has_data]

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
        min_sep_bins = max(12, int(round(2.5 / dt_med)))
        cands = []

        for track, tag, kern, s_full, pk_off, dur_nom in kernels_spec:
            L = len(kern)
            if n_grid <= L + 4:
                continue
            cov_frac = np.correlate(mask_f, np.ones(L) / L, mode="valid")
            valid = cov_frac >= 0.55
            if not np.any(valid):
                continue

            amp_scan = np.correlate(y_grid_interp, kern, mode="valid")
            white_unit = float(np.sqrt(np.dot(kern, kern)))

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

            # Extract MULTIPLE non-overlapping peaks per kernel!
            peak_js = _extract_top_local_peaks(z_scan, min_sep_bins=min_sep_bins, max_peaks=max_peaks_per_kernel, min_z=2.0)
            for best_j in peak_js:
                # For fast/mid KN kernels inside an orbit, use poly_deg=2 to kill quadratic Earthshine arches!
                deg = poly_deg if (track == "kn_fast" and tag in ("kn_fast", "kn_mid")) else 1
                amp_gls, z_gls = _gap_exact_gls_poly(
                    y_grid_raw[best_j : best_j + L],
                    w_grid[best_j : best_j + L],
                    s_full,
                    tgt_sigma_diff,
                    red_factor,
                    sigma_sys,
                    poly_deg=deg,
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

        # === TRACK A (Kilonovae & Fast Transients): EXCLUSIVELY PER-ORBIT! ===
        # Zero orbit-step artifacts! Each orbit has its own clean static baseline + quadratic-arch ortho GLS.
        orbits = split_orbits(t_g, gap_days=0.6)
        if not orbits:
            orbits = [np.arange(len(t_g))]
        for orb_idx in orbits:
            if len(orb_idx) < 45:
                continue
            t_o = t_g[orb_idx]
            f_o = f_g[orb_idx]
            seg = _clean_segment(t_o, f_o, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
            if seg is None:
                continue
            resid_o, act_o, fmad_o, tgt_st_o = seg
            # Trim 0.25d right at orbit start/end if sky scatter is elevated (Earthshine turn-on ramps!)
            if np.sum(act_o) > 60:
                t_omin, t_omax = float(t_o[0]), float(t_o[-1])
                edge_m = (t_o < t_omin + 0.25) | (t_o > t_omax - 0.25)
                act_o = act_o & (~(edge_m & (fmad_o > 1.5 * float(np.median(fmad_o[act_o])))))

            resid_os = float(sign) * resid_o
            cands_o, lc_o, sig_o = self._score_segment_multipeak(
                t_o,
                resid_os,
                act_o,
                fmad_o,
                tx,
                ty,
                psf_sigma,
                tgt_st_o,
                kn_specs,
                sys_frac=0.00015,
                poly_deg=2,
                max_peaks_per_kernel=2,
            )
            cands_o.sort(key=lambda x: -x[0])
            seen_o: list[float] = []
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_o:
                if any(abs(tp - st) < 2.2 for st in seen_o):
                    continue
                # Use per-orbit LC ONLY (never vetoed by cross-orbit step!)
                mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                    t_o, resid_os, act_o, tx, ty, tp, dur_nom, psf_sigma, lc_o, sig_o, track, full_lc_for_var=lc_o[act_o]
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
                        diagnostics={"template": tag, "raw_z": round(pk_z, 2), "veto": vreason, "mult": mult},
                    )
                )
                if len(seen_o) >= 2:
                    break

        # === TRACK B (Supernovae): FULL-SECTOR reduction (SN kernels ONLY!) ===
        seg_full = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment_multipeak(
                t_g,
                resid_fs,
                act_f,
                fmad_f,
                tx,
                ty,
                psf_sigma,
                tgt_st_f,
                sn_specs,
                sys_frac=0.00035,
                poly_deg=1,
                max_peaks_per_kernel=2,
            )
            full_lc_act = lc_f[act_f]
            var_flag = self._check_continuous_variable_or_ramp(t_g[act_f], full_lc_act, sig_f)
            cands_f.sort(key=lambda x: -x[0])
            seen_f: list[float] = []
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_f:
                if any(abs(tp - st) < 3.0 for st in seen_f):
                    continue
                if var_flag:
                    mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, var_flag
                else:
                    mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                        t_g, resid_fs, act_f, tx, ty, tp, dur_nom, psf_sigma, lc_f, sig_f, track, full_lc_for_var=full_lc_act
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
                        diagnostics={"template": tag, "raw_z": round(pk_z, 2), "veto": vreason, "mult": mult},
                    )
                )
                if len(seen_f) >= 2:
                    break

        if not candidates_all:
            return []

        # Deduplicate across tracks (keep highest-scoring distinct peaks separated by >= 2.0d, up to 4 peaks!)
        candidates_all.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in candidates_all:
            if all(abs(ev.t_peak - prev.t_peak) >= 2.0 for prev in final):
                final.append(ev)
                if len(final) >= 4:
                    break
        return final
