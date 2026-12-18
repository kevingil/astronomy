"""v7_drift_ortho_glrt: Linear-drift-orthogonal ([1, t]-projected) Dual-Orbit GLRT!

Key breakthrough from v6 Dev-Bench diagnostics:
  - In v6, a single pure linear ramp (GAL_G2389_S17: -184 -> +148 e-/s, R^2=0.996)
    scored 104.2 on sn_rise_long and masked the entire faint KN & SN population.
  - Projecting BOTH KN flanking kernels AND SN hinged/peaked kernels strictly orthogonal
    to [1, t] (constant offset + linear drift) yields EXACTLY ZERO response to any linear
    drift/ramp while retaining full sensitivity to genuine explosion hinges (flat baseline ->
    fireball rise), peaks, and fades!
  - Adds a clean quiet-baseline / no-flat-floor veto to reject 28-day sinusoidal variable
    stars (like GAL_G1513_S20) symmetrically under both sign=+1 and sign=-1.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag, make_tess_epsf
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v4_glrt_whitened import _bartlett_filter_variance, _build_flanking_kn_kernels
from .v5_dual_orbit_glrt import _clean_segment, _fast_fft_autocorr
from .v6_precision_glrt import PrecisionGlrtDetectorV6


def _build_drift_ortho_sn_kernels(dt_days: float) -> list[tuple[str, np.ndarray, int, float]]:
    """Build SN templates strictly orthogonal to BOTH constant AND linear drift [1, t]!

    Because a real SN either explodes from a flat pre-explosion baseline (positive 2nd
    derivative / hinge) or peaks and rolls over inside the sector (negative 2nd derivative
    at peak, convex hump), projecting [pre-flat, SN_shape, post] orthogonal to [1, t]
    gives ZERO response on pure linear ramps (like GAL_G2389_S17) while detecting real SNe!
    """
    out = []
    # 1. Hinged fireball rises (flat pre-explosion baseline + t^1.8 rise -> strong hinge curvature!)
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
            # Broad SN peak (rise 40%, fade 60%)
            sig = np.where(u <= 0.35, (u / 0.35) ** 1.6, np.exp(-1.4 * (u - 0.35) / 0.65))
        elif shape == "plateau":
            sig = np.clip(u / 0.22, 0.0, 1.0)
        else:
            # Early-sector SN decaying to flat late floor
            sig = np.exp(-2.8 * u)

        L = n_pre + n_sig + n_post
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pre : n_pre + n_sig] = sig
        pk_off = n_pre + int(np.argmax(sig))

        # Project strictly orthogonal to [1, t] -> ZERO response on any linear ramp!
        t_ax = np.linspace(-1.0, 1.0, L)
        M = np.column_stack([np.ones(L), t_ax])
        coef = np.linalg.lstsq(M, s_full, rcond=None)[0]
        k = s_full - M @ coef
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            k = k / proj
            out.append((tag, k, pk_off, span * 0.5))
    return out


class DriftOrthoGlrtDetectorV7(PrecisionGlrtDetectorV6):
    name = "v7_drift_ortho_glrt"
    version = "7.0"

    def _check_sine_variable(self, y_var: np.ndarray, tgt_sigma_diff: float) -> bool:
        """Sign-symmetric check for continuous large-amplitude sinusoidal/Mira variables
        (like GAL_G1513_S20) that oscillate continuously with NO flat quiet baseline."""
        if len(y_var) < 60:
            return False
        sm_win = min(40, max(9, len(y_var) // 16))
        y_sm = uniform_filter1d(y_var, size=sm_win, mode="nearest")
        ymin, ymax = float(np.min(y_sm)), float(np.max(y_sm))
        rng = ymax - ymin
        if rng <= 10.0 * tgt_sigma_diff:
            return False
        # Measure fraction of the sector that is "quiet/flat" (small local 1-day slope |dy/dt|)
        # A real KN or SN has a quiet pre-explosion or post-fade floor (or plateau) where |slope| is tiny;
        # a 25-30d sinusoidal Mira variable has huge slope across >75% of the entire sector AND
        # matches a pure single sinusoid with R^2 > 0.88!
        u = np.linspace(0.0, 1.0, len(y_sm))
        # Fit best sinusoid with period in [10d, 38d] (cycles k in [0.7, 2.6] across sector)
        y0 = y_sm - np.mean(y_sm)
        ss_tot = float(np.sum(y0**2))
        if ss_tot <= 1e-12:
            return False
        best_r2 = 0.0
        for cyc in (0.8, 1.0, 1.25, 1.5, 2.0, 2.5):
            X = np.column_stack([np.ones_like(u), np.sin(2.0 * np.pi * cyc * u), np.cos(2.0 * np.pi * cyc * u)])
            beta = np.linalg.lstsq(X, y_sm, rcond=None)[0]
            resid = y_sm - X @ beta
            r2 = 1.0 - float(np.sum(resid**2)) / ss_tot
            if r2 > best_r2:
                best_r2 = r2
        # Also check flat-floor fraction: slope per 1/10th of sector
        step = max(3, len(y_sm) // 12)
        slopes = np.abs(y_sm[step:] - y_sm[:-step]) / rng
        flat_frac = float(np.mean(slopes < 0.06))
        # Huge-amplitude (> 20*sigma_diff) continuous sine wave with almost no flat baseline -> Mira/Cepheid!
        if rng > 20.0 * tgt_sigma_diff and best_r2 > 0.90 and flat_frac < 0.15:
            return True
        return False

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
        sn_specs = [("sn_slow", *x) for x in _build_drift_ortho_sn_kernels(dt_med)]

        candidates_all: list[CandidateEvent] = []

        # Full-sector reduction
        seg_full = _clean_segment(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        full_lc_act = None
        is_sine_var = False
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment_kernels(
                t_g, resid_fs, act_f, fmad_f, tx, ty, psf_sigma, tgt_st_f, kn_specs + sn_specs, sys_frac=0.0005
            )
            full_lc_act = lc_f[act_f]
            is_sine_var = self._check_sine_variable(full_lc_act, sig_f)
            cands_f.sort(key=lambda x: -x[0])
            seen_t: list[float] = []
            evals = 0
            for pk_z, track, tag, dur_nom, tp, pk_amp in cands_f:
                if evals >= 1 and any(abs(tp - st) < 2.0 for st in seen_t):
                    continue
                if is_sine_var:
                    mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, "var_sine"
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

        # Per-orbit KN reduction (zero orbit-step noise!)
        orbits = split_orbits(t_g, gap_days=0.6)
        if len(orbits) >= 2 and not is_sine_var:
            for orb_idx in orbits:
                if len(orb_idx) < 40:
                    continue
                seg = _clean_segment(t_g[orb_idx], f_g[orb_idx], tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
                if seg is None:
                    continue
                resid_o, act_o, fmad_o, tgt_st_o = seg
                resid_os = float(sign) * resid_o
                cands_o, lc_o, sig_o = self._score_segment_kernels(
                    t_g[orb_idx], resid_os, act_o, fmad_o, tx, ty, psf_sigma, tgt_st_o, kn_specs, sys_frac=0.00025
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
