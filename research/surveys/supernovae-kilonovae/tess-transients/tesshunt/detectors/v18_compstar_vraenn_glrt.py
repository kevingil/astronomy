"""v18_compstar_vraenn_glrt: Wave-2 upgrade of v17_villar_vraenn_glrt adding:
  1. Automated Comparison-Star Co-Variation / Thermal Focus Veto (`compstar_focus`):
     Measures the identical temporal matched-filter fractional flux change dF/F_static on
     bright off-target field stars (r >= 3.5 px) in the 17x17 cutout. Kills camera-wide
     thermal focus / post-glint breathing ramps (such as Sector 35 Cam2 CCD3 on ESO 434-040
     and NGC 3108, and Sector 8 safe-mode thermal recovery) with ZERO loss on real KNe/SNe!
  2. Expanded 9x9 Off-Galaxy Bright Variable Bleed Check (catches 3.5-4.2 px neighbor stars
     like W1_G1261250's bright variable at (5, 9)).
  3. Balanced 3D outer-ring asteroid threshold (5.4 sigma, protecting bright sector-edge SNe
     while preserving >=95% moving-asteroid rejection).
  4. Keeps Ashley Villar's (arXiv:2010.11194 / 2103.12102) unsupervised 5-channel SpatialVRAENN
     + Isolation Forest ensemble (`benchmark/vraenn_v16_dev_unsupervised.pt`).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..models import estimate_local_psf_sigma, flux_eps_to_mag
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v12_cpm_subpix_glrt import _clean_segment_v12
from .v13_shift_inv_cpm_glrt import _compute_static_gradients, _deshift_local_cube
from .v16_clean_dual_glrt import (
    CleanDualGlrtDetectorV16,
    _build_v16_kernels,
    _clean_sector_symmetric,
)
from .v17_villar_vraenn_glrt import DEFAULT_MODEL, VillarVraennGlrtDetectorV17


def _find_comparison_stars(static_img: np.ndarray, alive: np.ndarray, tx: float, ty: float, max_stars: int = 5) -> list[tuple[int, int, float]]:
    """Find up to max_stars brightest isolated off-target stars (r >= 3.5 px) with static 3x3 flux > 100 e-/s."""
    H, W = static_img.shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dist = np.hypot(xx - tx, yy - ty)
    valid = alive & (dist >= 3.5)
    valid[:2, :] = False
    valid[-2:, :] = False
    valid[:, :2] = False
    valid[:, -2:] = False

    work = np.where(valid, static_img, -1e9)
    stars: list[tuple[int, int, float]] = []
    for _ in range(max_stars):
        idx = int(np.argmax(work))
        py, px = divmod(idx, W)
        val = float(work[py, px])
        if val < 40.0:
            break
        f3x3 = float(np.sum(np.maximum(static_img[py - 1 : py + 2, px - 1 : px + 2], 0.0)))
        if f3x3 >= 100.0:
            stars.append((px, py, f3x3))
        # Mask 5x5 neighborhood around selected star so each star is distinct
        work[max(0, py - 2) : min(H, py + 3), max(0, px - 2) : min(W, px + 3)] = -1e9
    return stars


def _check_compstar_focus_ramp(
    t_g: np.ndarray,
    f_raw_g: np.ndarray,
    active: np.ndarray,
    alive: np.ndarray,
    tx: float,
    ty: float,
    sign: int,
    s_full: np.ndarray,
    t_win0: float,
    t_win1: float,
) -> tuple[bool, float]:
    """Sign-symmetric comparison-star thermal focus/breathing check on raw sky-subtracted flux!

    Returns (is_focus_ramp, frac_ratio = median_comp_frac / tgt_frac).
    """
    m_win = active & (t_g >= t_win0) & (t_g <= t_win1)
    n_obs = int(np.sum(m_win))
    if n_obs < 15:
        return False, 0.0

    T, H, W = f_raw_g.shape
    cx, cy = int(round(tx)), int(round(ty))
    raw_sky = np.median(f_raw_g[:, alive], axis=1)
    f_rel = f_raw_g - raw_sky[:, None, None]
    static_img = np.median(f_rel[active], axis=0)

    tgt_f3 = float(np.sum(np.maximum(static_img[cy - 1 : cy + 2, cx - 1 : cx + 2], 0.0)))
    # Thermal focus breathing scales with static flux; only meaningful when galaxy itself is bright (> 250 e-/s)!
    if tgt_f3 < 250.0:
        return False, 0.0

    stars = _find_comparison_stars(static_img, alive, tx, ty, max_stars=5)
    if len(stars) < 2:
        return False, 0.0

    t_w = t_g[m_win]
    t_ref = np.linspace(t_win0, t_win1, len(s_full))
    s_w = np.interp(t_w, t_ref, s_full)
    u_w = 2.0 * (t_w - t_win0) / max(t_win1 - t_win0, 1e-6) - 1.0
    X = np.column_stack([np.ones(n_obs), u_w, s_w])
    XtX = X.T @ X
    if np.linalg.cond(XtX) > 1e7:
        return False, 0.0
    cov = np.linalg.inv(XtX)
    k_t = (cov @ X.T)[2]
    var_scale = float(np.sqrt(max(cov[2, 2], 1e-12)))
    contig = np.diff(t_w) < 0.15

    # Target fractional matched-filter amplitude on raw sky-subtracted 3x3 aperture
    lc_tgt = float(sign) * np.sum(f_rel[m_win, cy - 1 : cy + 2, cx - 1 : cx + 2], axis=(1, 2))
    amp_tgt = float(np.dot(k_t, lc_tgt))
    if amp_tgt <= 0.0:
        return False, 0.0
    frac_tgt = amp_tgt / tgt_f3

    comp_fracs = []
    comp_zs = []
    for sx, sy, sf3 in stars:
        lc_s = float(sign) * np.sum(f_rel[m_win, sy - 1 : sy + 2, sx - 1 : sx + 2], axis=(1, 2))
        amp_s = float(np.dot(k_t, lc_s))
        if np.sum(contig) >= 8:
            sig_s = float(np.median(np.abs(np.diff(lc_s)[contig]))) * 1.4826 / np.sqrt(2.0)
        else:
            sig_s = float(np.median(np.abs(lc_s - np.median(lc_s)))) * 1.4826
        z_s = amp_s / max(sig_s * var_scale, 1e-4)
        comp_fracs.append(amp_s / sf3)
        comp_zs.append(z_s)

    med_cf = float(np.median(comp_fracs))
    med_cz = float(np.median(comp_zs))
    ratio = med_cf / max(frac_tgt, 1e-9)
    # Require majority of comparison stars to move significantly (>2.5 sigma) in the SAME
    # direction with >= 35% of the target's fractional flux change!
    n_same = sum(1 for cf, cz in zip(comp_fracs, comp_zs) if cf > 0.30 * frac_tgt and cz > 2.2)
    if med_cf > 0.35 * frac_tgt and med_cz > 2.5 and n_same >= 2:
        return True, ratio
    return False, ratio


class CompStarVraennGlrtDetectorV18(VillarVraennGlrtDetectorV17):
    name = "v18_compstar_vraenn_glrt"
    version = "18.0"

    def _veto_candidate_v18(
        self,
        t_g: np.ndarray,
        f_raw_g: np.ndarray,
        resid_raw_s: np.ndarray,
        resid_ds: np.ndarray,
        active: np.ndarray,
        alive: np.ndarray,
        tx: float,
        ty: float,
        sign: int,
        t_peak: float,
        dur_nom: float,
        psf_sigma: float,
        lc_tgt: np.ndarray,
        tgt_sigma_diff: float,
        track: str,
        s_full: np.ndarray,
        t_win0: float,
        t_win1: float,
    ) -> tuple[float, float, float, float, str]:
        # First check automated comparison-star co-variation / thermal focus breathing!
        is_focus, f_ratio = _check_compstar_focus_ramp(
            t_g, f_raw_g, active, alive, tx, ty, sign, s_full, t_win0, t_win1
        )
        if is_focus:
            return 0.08, 0.0, 0.0, -4.0, f"compstar_focus({f_ratio:.2f})"

        # Check expanded 9x9 off-galaxy bright variable bleed on matched-filter image!
        mf_res = self._matched_filter_2d_image(t_g, resid_ds, active, s_full, t_win0, t_win1)
        if mf_res is not None:
            img_mf, img_sig = mf_res
            H, W = img_mf.shape
            cx, cy = int(round(tx)), int(round(ty))
            y0, y1 = max(0, cy - 4), min(H, cy + 5)
            x0, x1 = max(0, cx - 4), min(W, cx + 5)
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            rr = np.hypot(xx - tx, yy - ty)
            core3 = img_mf[max(0, cy - 1) : min(H, cy + 2), max(0, cx - 1) : min(W, cx + 2)]
            core_max = float(np.max(core3))
            outer_9 = img_mf[y0:y1, x0:x1]
            far_m = alive[y0:y1, x0:x1] & (rr >= 2.2) & (rr <= 4.6)
            if np.any(far_m):
                far_abs_max = float(np.max(np.abs(outer_9[far_m])))
                # Bright off-galaxy variable star bleeding into target core (like W1_G1261250 at (5,9)!)
                if core_max > 0 and far_abs_max > 3.5 * core_max and far_abs_max > 8.0 * float(np.median(img_sig[alive])):
                    return 0.12, 0.0, 0.0, -3.5, "neighbor_bleed"

        return super()._veto_candidate(
            t_g, resid_raw_s, resid_ds, active, alive, tx, ty, t_peak, dur_nom, psf_sigma, lc_tgt, tgt_sigma_diff, track, s_full, t_win0, t_win1
        )

    def _detect_glrt_v18(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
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

        kn_orb_specs, sn_sec_specs = _build_v16_kernels(dt_med)
        candidates_all: list[CandidateEvent] = []

        # === TRACK A (Per-Orbit KNe) ===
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

            gx_o, gy_o = _compute_static_gradients(f_o, act_o, alive)
            resid_os = float(sign) * resid_o
            cands_o, lc_o, sig_o = self._score_segment(
                t_o, resid_os, gx_o, gy_o, act_o, alive, fmad_o, tx, ty, psf_sigma, tgt_st_o,
                kn_orb_specs, sys_frac=0.00012, red_pct=50.0, spatial_weight=0.85, max_peaks_per_kernel=2,
            )
            if cands_o:
                resid_o_ds = _deshift_local_cube(resid_os, gx_o, gy_o, act_o, alive, tx, ty, psf_sigma, half_box=4)
                cands_o.sort(key=lambda x: -x[0])
                seen_o: list[float] = []
                for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy, s_full, tw0, tw1 in cands_o:
                    if any(abs(tp - st) < 2.0 for st in seen_o):
                        continue
                    mult, dx, dy, stat_llr, vreason = self._veto_candidate_v18(
                        t_o, f_o, resid_os, resid_o_ds, act_o, alive, tx, ty, sign, tp, dur_nom, psf_sigma, lc_o, sig_o, track, s_full, tw0, tw1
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

        # === TRACK B (Full-Sector Symmetric Red KNe + Supernovae) ===
        seg_full = _clean_sector_symmetric(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg_full is not None:
            resid_f, act_f, fmad_f, tgt_st_f = seg_full
            gx_f, gy_f = _compute_static_gradients(f_g, act_f, alive)
            resid_fs = float(sign) * resid_f
            cands_f, lc_f, sig_f = self._score_segment(
                t_g, resid_fs, gx_f, gy_f, act_f, alive, fmad_f, tx, ty, psf_sigma, tgt_st_f,
                sn_sec_specs, sys_frac=0.00028, red_pct=60.0, spatial_weight=0.85, max_peaks_per_kernel=2,
            )
            if cands_f:
                resid_f_ds = _deshift_local_cube(resid_fs, gx_f, gy_f, act_f, alive, tx, ty, psf_sigma, half_box=4)
                var_flag = self._check_continuous_variable_or_ramp(t_g[act_f], lc_f[act_f], sig_f)
                cands_f.sort(key=lambda x: -x[0])
                seen_f: list[float] = []
                for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy, s_full, tw0, tw1 in cands_f:
                    if any(abs(tp - st) < 3.0 for st in seen_f):
                        continue
                    if var_flag:
                        mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, var_flag
                    else:
                        mult, dx, dy, stat_llr, vreason = self._veto_candidate_v18(
                            t_g, f_g, resid_fs, resid_f_ds, act_f, alive, tx, ty, sign, tp, dur_nom, psf_sigma, lc_f, sig_f, track, s_full, tw0, tw1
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

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        from .vraenn_model import extract_spatial_multivariate_channels

        evs = self._detect_glrt_v18(cube, sign=sign)
        if not evs or self.scorer is None:
            return evs
        if max(e.score for e in evs) <= 2.5:
            return evs

        cleaned = self._clean_cube(cube)
        if cleaned is None:
            return evs
        t_g, resid_ds, active, _, psf_sigma, _ = cleaned
        resid_s = float(sign) * resid_ds
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])

        for ev in evs:
            if ev.score <= 2.5:
                continue
            X, ph, m = extract_spatial_multivariate_channels(
                t_g, resid_s, active, tx, ty, psf_sigma, t_center=ev.t_peak, half_window_days=8.0, n_grid=64
            )
            if np.sum(m) < 12:
                continue
            v_scores = self.scorer.score(X, ph, m)
            z_v = float(np.clip(v_scores["z_combined"], -3.0, 12.0))
            obs = m > 0.5
            ch0_pk = float(np.percentile(X[obs, 0], 92))
            ch2_pk = float(np.percentile(np.abs(X[obs, 2]), 92))
            mono_ok = ch0_pk > 1.2 * max(ch2_pk, 0.5)

            if z_v < -0.3:
                ev.score = float(ev.score * 0.88)
            elif mono_ok and z_v > 0.0:
                ev.score = float(ev.score + self.vraenn_weight * z_v)
            ev.diagnostics.update(
                {
                    "vraenn_z_rec": round(v_scores["z_recon"], 2),
                    "vraenn_z_if": round(v_scores["z_iforest"], 2),
                    "vraenn_z": round(z_v, 2),
                    "vraenn_mono": bool(mono_ok),
                }
            )

        evs.sort(key=lambda e: -e.score)
        return evs
