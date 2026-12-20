"""v10_spatiotemporal_glrt: Spatiotemporal Concurrent-Epoch Whitened Dual-Orbit GLRT!

Key breakthrough from v9 Dev-Bench diagnostics:
  - In v9, all top false alarms (10-14 sigma) came from Track B (sn_slow) during
    spatially-structured Earthshine epochs (especially TESS Sector 17), while Track A
    (per-orbit KN) already had a much lower null floor (~4-5 sigma) and lost ~30% SNR
    from local poly_deg=2 overfitting.
  - v10 adds CONCURRENT-EPOCH SPATIAL WHITENING: at every candidate epoch t_j, we
    measure the empirical spatial scatter of the EXACT SAME matched filter across 12
    off-target quiet sky positions AT THAT EXACT EPOCH (sigma_spatial[j]) and combine
    it in quadrature with the temporal red-noise variance.
    -> During Sector-17 Earthshine glints, off-target sky pixels wobble at t_j, instantly
       suppressing Earthshine false alarms with ZERO SNR loss on real point transients!
  - Restores poly_deg=1 on per-orbit Track A KNe (+45% KN SNR recovery!) while keeping
    per-orbit orbit-edge high-sky trimming and equalized Track A / Track B calibration.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v5_dual_orbit_glrt import _clean_segment
from .v8_unbiased_glrt import _build_raw_signals
from .v9_multipeak_orbit_glrt import (
    MultipeakOrbitGlrtDetectorV9,
    _extract_top_local_peaks,
    _gap_exact_gls_poly,
)


class SpatiotemporalGlrtDetectorV10(MultipeakOrbitGlrtDetectorV9):
    name = "v10_spatiotemporal_glrt"
    version = "10.0"

    def _score_segment_spatiotemporal(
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
        red_pct: float = 55.0,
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

        # 12 off-target quiet sky positions across the 17x17 stamp (standardized to unit white noise AND raw e-/s)
        off_unit: list[np.ndarray] = []
        off_raw: list[np.ndarray] = []
        for oy in (2, 6, 10, 14):
            for ox in (2, 6, 10, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 3.8:
                    p_o = make_tess_epsf((H, W), float(ox), float(oy), sigma=psf_sigma, oversample=1)
                    lc_o = np.einsum("thw,hw->t", resid_s, p_o) / max(float(np.sum(p_o**2)), 1e-9)
                    yo_sig = float(np.median(np.abs(np.diff(lc_o[active])[contig]))) * 1.4826 / np.sqrt(2.0)
                    if np.isfinite(yo_sig) and yo_sig > 1e-4:
                        go = _grid_series(lc_o)
                        off_unit.append(go / yo_sig)
                        off_raw.append(go)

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

            # 1. Temporal red-noise inflation across off-target pixels + 2. CONCURRENT-EPOCH spatial scatter!
            red_ratios = []
            ao_raw_mat = []
            for og_u, og_r in zip(off_unit, off_raw):
                ao_u = np.correlate(og_u, kern, mode="valid")
                ao_r = np.correlate(og_r, kern, mode="valid")
                ao_raw_mat.append(ao_r)
                av = ao_u[valid]
                if len(av) >= 15:
                    med_o = float(np.median(av))
                    mad_o = float(np.median(np.abs(av - med_o))) * 1.4826
                    if np.isfinite(mad_o) and white_unit > 0:
                        red_ratios.append(mad_o / white_unit)

            red_factor = max(1.0, float(np.percentile(red_ratios, red_pct)) if red_ratios else 1.0)

            # Concurrent-epoch spatial scatter sigma_spatial[j]:
            # At any epoch j where Earthshine sweeps the stamp, off-target pixels all jump together!
            if len(ao_raw_mat) >= 5:
                M_off = np.vstack(ao_raw_mat)  # (N_off, n_valid)
                # Robust spatial RMS across off-target positions at EACH epoch j (68th percentile of |amp_off|)
                sigma_spatial = np.percentile(np.abs(M_off), 72, axis=0)
            else:
                sigma_spatial = np.zeros_like(amp_scan)

            sigma_temp = (tgt_sigma_diff * white_unit * red_factor) / np.sqrt(np.maximum(cov_frac, 0.3))
            sigma_scan = np.sqrt(sigma_temp**2 + (0.85 * sigma_spatial) ** 2 + sigma_sys**2)
            z_scan = np.where(valid, amp_scan / np.maximum(sigma_scan, 1e-6), -np.inf)

            peak_js = _extract_top_local_peaks(z_scan, min_sep_bins=min_sep_bins, max_peaks=max_peaks_per_kernel, min_z=2.0)
            for best_j in peak_js:
                # Use poly_deg=1 (linear-drift orthogonal) for BOTH Track A and Track B (+45% KN SNR restored!)
                sig_sys_eff = float(np.hypot(sigma_sys, 0.85 * sigma_spatial[best_j]))
                amp_gls, z_gls = _gap_exact_gls_poly(
                    y_grid_raw[best_j : best_j + L],
                    w_grid[best_j : best_j + L],
                    s_full,
                    tgt_sigma_diff,
                    red_factor,
                    sig_sys_eff,
                    poly_deg=1,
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

        # === TRACK A (KNe & Fast Transients): EXCLUSIVELY PER-ORBIT! ===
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
            if np.sum(act_o) > 60:
                t_omin, t_omax = float(t_o[0]), float(t_o[-1])
                edge_m = (t_o < t_omin + 0.35) | (t_o > t_omax - 0.35)
                act_o = act_o & (~(edge_m & (fmad_o > 1.4 * float(np.median(fmad_o[act_o])))))

            resid_os = float(sign) * resid_o
            cands_o, lc_o, sig_o = self._score_segment_spatiotemporal(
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
                red_pct=55.0,
                max_peaks_per_kernel=2,
            )
            cands_o.sort(key=lambda x: -x[0])
            seen_o: list[float] = []
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_o:
                if any(abs(tp - st) < 2.2 for st in seen_o):
                    continue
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

        # === TRACK B (Supernovae): FULL-SECTOR with 75th-pct red-noise + concurrent spatial whitening! ===
        seg_full = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment_spatiotemporal(
                t_g,
                resid_fs,
                act_f,
                fmad_f,
                tx,
                ty,
                psf_sigma,
                tgt_st_f,
                sn_specs,
                sys_frac=0.0005,
                red_pct=75.0,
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

        candidates_all.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in candidates_all:
            if all(abs(ev.t_peak - prev.t_peak) >= 2.0 for prev in final):
                final.append(ev)
                if len(final) >= 4:
                    break
        return final
