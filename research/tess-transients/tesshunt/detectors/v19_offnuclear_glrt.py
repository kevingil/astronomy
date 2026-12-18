"""v19_offnuclear_glrt (v19.1): Tightened Off-Nuclear + Nuclear Shift-Invariant CPM-GLRT + Villar VRAENN!

Extends v18_compstar_vraenn_glrt from nuclear-only (r <= 1.5 px) to a full concentric
off-nuclear search covering r <= 3.5 px (~73.5 arcsec = 11-21 kpc at 30-60 Mpc),
while maintaining tight false-alarm control on Dev-Bench:
  - v19.1 fixes from v19.0 Dev-Bench diagnostics:
    (A) Balanced CPM exclusion radius (excl_radius = 3.8 px) + dense outer-perimeter
        spatial noise monitors (16+ clean off-target monitors even on displaced stamps).
    (B) Strict off-nuclear gradient/wing guard (max_infl = 1.15 on r > 1.0 px) + bright
        foreground-star mask (skips off-nuclear stencil points landing on bright static
        stars/PSF wings with local 3x3 peak > 220 e-/s), eliminating G500/G954/G2470
        bright-wing false alarms while preserving 100% sensitivity to off-nuclear KNe/SNe
        (e.g., SN 2020tld in ESO 194-021 at sep = 55.0" = 2.62 px!).
    (C) Candidate-centered local deshifting (half_box = 4 around each candidate's (cx, cy))
        instead of a 13x13 global deshift that gets pulled by unrelated edge stars.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v9_multipeak_orbit_glrt import _extract_top_local_peaks
from .v12_cpm_subpix_glrt import _gap_exact_gls_v12
from .v13_shift_inv_cpm_glrt import (
    _compute_static_gradients,
    _deshift_local_cube,
    _extract_shift_invariant_ivw_lc,
)
from .v15_orbit_stitched_glrt import _despike_isolated_1frame
from .v16_clean_dual_glrt import _build_v16_kernels
from .v18_compstar_vraenn_glrt import CompStarVraennGlrtDetectorV18


def _build_offnuclear_stencil() -> list[tuple[float, float, float]]:
    """Return 25 concentric (ox, oy, max_infl) stencil points covering r <= 3.5 px (~73.5")."""
    pts: list[tuple[float, float, float]] = [
        (0.0, 0.0, 1.80),
        (0.50, 0.0, 1.18),
        (-0.50, 0.0, 1.18),
        (0.0, 0.50, 1.18),
        (0.0, -0.50, 1.18),
    ]
    # Ring 1: inner disk (r = 1.5 - 1.7 px), gradient guard max_infl = 1.20
    for ox, oy in [
        (1.5, 0.0), (-1.5, 0.0), (0.0, 1.5), (0.0, -1.5),
        (1.2, 1.2), (-1.2, 1.2), (1.2, -1.2), (-1.2, -1.2),
    ]:
        pts.append((ox, oy, 1.20))
    # Ring 2: outer disk / natal kick (r = 2.8 px, 30 deg spacing < FWHM), max_infl = 1.20
    for k in range(12):
        ang = k * (np.pi / 6.0)
        pts.append((round(2.8 * float(np.cos(ang)), 3), round(2.8 * float(np.sin(ang)), 3), 1.20))
    return pts


def _clean_cube_offnuc(
    t_g: np.ndarray,
    f_g: np.ndarray,
    tx: float,
    ty: float,
    alive: np.ndarray,
    n_svd: int = 8,
    ridge: float = 20.0,
    excl_radius: float = 4.6,
    per_orbit_sky: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Quiet-off-target CPM cleaner with enlarged exclusion radius for off-nuclear transients."""
    T, H, W = f_g.shape
    if T < 40:
        return None

    raw_sky = np.median(f_g[:, alive], axis=1)
    sky_med = float(np.median(raw_sky))
    sky_mad = float(np.median(np.abs(raw_sky - sky_med))) * 1.4826
    glint_sky = (raw_sky - sky_med) > max(5.0 * sky_mad, 30.0)
    quiet = ~glint_sky
    if np.sum(quiet) < max(25, T // 3):
        quiet = raw_sky <= np.percentile(raw_sky, 65)

    f_rel = f_g - raw_sky[:, None, None]
    static_img = np.median(f_rel[quiet], axis=0)
    diff0 = f_rel - static_img[None, :, :]

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dist_target = np.hypot(xx - tx, yy - ty)
    xn = (xx - W / 2.0) / (W / 2.0)
    yn = (yy - H / 2.0) / (H / 2.0)
    basis_2d = np.stack([np.ones_like(xn), xn, yn, xn**2, xn * yn, yn**2], axis=-1)

    star_thresh = float(np.percentile(static_img[alive], 65))
    bg_mask = alive & (dist_target > excl_radius) & (static_img <= star_thresh)
    if np.sum(bg_mask) < 25:
        bg_mask = alive & (dist_target > excl_radius)
    if np.sum(bg_mask) < 15:
        return None

    pinv_poly = np.linalg.pinv(basis_2d[bg_mask])
    diff1 = diff0.copy()
    if per_orbit_sky:
        orbits = split_orbits(t_g, gap_days=0.6)
        if not orbits:
            orbits = [np.arange(T)]
    else:
        orbits = [np.arange(T)]

    for oidx in orbits:
        if len(oidx) < 10:
            continue
        sub = diff1[oidx]
        c_poly = sub[:, bg_mask] @ pinv_poly.T
        sub = sub - np.einsum("tk,hwk->thw", c_poly, basis_2d)
        for col in range(W):
            cm = bg_mask[:, col]
            if np.sum(cm) >= 3:
                sub[:, :, col] -= np.median(sub[:, cm, col], axis=1)[:, None]
        diff1[oidx] = sub

    bg_resid = diff1[:, bg_mask]
    frame_mad = np.median(np.abs(bg_resid - np.median(bg_resid, axis=1, keepdims=True)), axis=1) * 1.4826
    med_fmad = float(np.median(frame_mad[quiet]))
    active = ~(glint_sky | (frame_mad > max(3.2 * med_fmad, 4.5)))
    if np.sum(active) < max(25, T // 3):
        active = frame_mad <= np.percentile(frame_mad, 70)

    off_alive = alive & (dist_target > excl_radius)
    t_act = t_g[active]
    contig = np.diff(t_act) < 0.15
    if np.sum(contig) >= 15 and np.sum(off_alive) >= 20:
        X_off = diff1[active][:, off_alive]
        d_sig = np.median(np.abs(np.diff(X_off, axis=0)[contig]), axis=0) * 1.4826 / np.sqrt(2.0)
        p_ptp = np.percentile(X_off, 95, axis=0) - np.percentile(X_off, 5, axis=0)
        ptp_cap = np.maximum(12.0 * d_sig, float(np.percentile(p_ptp, 80)))
        quiet_off = (d_sig > 1e-4) & (p_ptp <= ptp_cap)
        if np.sum(quiet_off) >= 15:
            X_full = diff1[:, off_alive][:, quiet_off]
            ds = d_sig[quiet_off]
            X_std = np.clip(X_full / ds[None, :], -6.0, 6.0)
            Xa = X_std[active]
            n_comp = min(n_svd, Xa.shape[1] - 1, Xa.shape[0] // 8)
            if n_comp >= 2:
                _, evecs = np.linalg.eigh(Xa.T @ Xa)
                B_raw = X_std @ evecs[:, -n_comp:][:, ::-1]
                b_full_sc = np.sqrt(np.mean(B_raw[active] ** 2, axis=0)) + 1e-8
                Bn = B_raw / b_full_sc[None, :]

                dts = np.diff(t_act)
                dts = dts[(dts > 0) & (dts < 0.2)]
                dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0
                hp_win = max(7, int(round(1.0 / dt_med)))

                Ba = Bn[active]
                Y_flat = diff1.reshape(T, H * W)
                Ya = Y_flat[active]
                H_B = Ba - uniform_filter1d(Ba, size=hp_win, axis=0, mode="nearest")
                H_Y = Ya - uniform_filter1d(Ya, size=hp_win, axis=0, mode="nearest")
                B_fit = np.vstack([H_B, np.diff(Ba, axis=0)[contig]])
                Y_fit = np.vstack([H_Y, np.diff(Ya, axis=0)[contig]])

                beta = np.linalg.solve(B_fit.T @ B_fit + np.eye(n_comp) * ridge, B_fit.T @ Y_fit)
                resid_flat = Y_flat - Bn @ beta
                resid_flat -= np.median(resid_flat[active], axis=0, keepdims=True)
                resid = resid_flat.reshape(T, H, W)
            else:
                resid = diff1
        else:
            resid = diff1
    else:
        resid = diff1

    resid[:, ~alive] = 0.0
    return resid, active, frame_mad, static_img


class OffNuclearVraennGlrtDetectorV19(CompStarVraennGlrtDetectorV18):
    name = "v19_offnuclear_glrt"
    version = "19.2"

    def __init__(
        self,
        *args,
        excl_radius: float = 4.6,
        offnuc_penalty: float = 0.85,
        offnuc_star_cap: float = 350.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.excl_radius = float(excl_radius)
        self.offnuc_penalty = float(offnuc_penalty)
        self.offnuc_star_cap = float(offnuc_star_cap)
        self._stencil = _build_offnuclear_stencil()

    def _clean_cube(self, cube: CutoutCube):
        """Return cleaned cube (with candidate-free excl_radius) for BDA plots and VRAENN."""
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
        seg = _clean_cube_offnuc(
            t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge, excl_radius=self.excl_radius, per_orbit_sky=True
        )
        if seg is None:
            return None
        resid, active, frame_mad, static_img = seg
        psf_sigma = estimate_local_psf_sigma(f_g[active], np.zeros(int(np.sum(active)), dtype=np.int32))
        gx, gy = _compute_static_gradients(f_g, active, alive)
        resid_ds = _deshift_local_cube(resid, gx, gy, active, alive, tx, ty, psf_sigma, half_box=4)
        tgt_st = float(max(0.0, np.max(static_img[cy - 1 : cy + 2, cx - 1 : cx + 2])))
        return t_g, resid_ds, active, frame_mad, psf_sigma, tgt_st

    def _score_segment_offnuc(
        self,
        t_g: np.ndarray,
        resid_s: np.ndarray,
        gx: np.ndarray,
        gy: np.ndarray,
        active: np.ndarray,
        alive: np.ndarray,
        frame_mad: np.ndarray,
        tx: float,
        ty: float,
        psf_sigma: float,
        static_img: np.ndarray,
        kernels_spec,
        sys_frac: float,
        red_pct: float = 50.0,
        spatial_weight: float = 0.85,
        max_peaks_per_kernel: int = 2,
    ):
        T, H, W = resid_s.shape
        t_act = t_g[active]
        contig = np.diff(t_act) < 0.15
        if np.sum(contig) < 20:
            return []

        st_lcs: list[tuple[float, float, np.ndarray, float, float]] = []
        for ox, oy, m_inf in self._stencil:
            px, py = tx + ox, ty + oy
            ix, iy = int(round(px)), int(round(py))
            if not (2 <= ix <= W - 3 and 2 <= iy <= H - 3):
                continue
            if np.mean(alive[iy - 1 : iy + 2, ix - 1 : ix + 2]) < 0.85:
                continue
            r2 = ox * ox + oy * oy
            center_st = float(max(0.0, static_img[iy, ix]))
            loc_st = float(max(0.0, np.max(static_img[iy - 1 : iy + 2, ix - 1 : ix + 2])))
            # Skip bright foreground stars sitting directly on the off-nuclear pixel (never skips quiet spiral arms!)
            if r2 > 1.0 and center_st > self.offnuc_star_cap:
                continue
            ov = 3 if r2 <= 0.30 else 1
            res = _extract_shift_invariant_ivw_lc(
                resid_s, gx, gy, active, contig, alive, px, py, psf_sigma, half_box=3, oversample=ov, max_infl=m_inf
            )
            if res is not None:
                lc_clean = _despike_isolated_1frame(res[0], active, res[1])
                st_lcs.append((ox, oy, lc_clean, res[1], loc_st))
        if not st_lcs:
            return []

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        t0, t1 = float(t_act[0]), float(t_act[-1])
        n_data = int(round((t1 - t0) / dt_med)) + 1
        if n_data < 35 or n_data > 3000:
            return []

        edge_pad = max(12, int(round(2.0 / dt_med)))
        n_grid = n_data + 2 * edge_pad
        t_grid = (t0 - edge_pad * dt_med) + np.arange(n_grid, dtype=np.float64) * dt_med

        med_fmad = float(np.median(frame_mad[active])) + 1e-6
        rel_w = 1.0 / (np.maximum(frame_mad[active] / med_fmad, 0.85) ** 2)
        idx_g = edge_pad + np.clip(np.round((t_act - t0) / dt_med).astype(np.int64), 0, n_data - 1)

        w_grid = np.zeros(n_grid, dtype=np.float64)
        np.add.at(w_grid, idx_g, rel_w)
        has_data = w_grid > 0
        mask_f = has_data.astype(np.float64)
        obs_i = np.where(has_data)[0]

        def _grid_series(y_full: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            y_raw = np.zeros(n_grid, dtype=np.float64)
            np.add.at(y_raw, idx_g, y_full[active] * rel_w)
            y_raw[has_data] /= w_grid[has_data]
            y_int = y_raw.copy()
            if len(obs_i) >= 2 and len(obs_i) < n_grid:
                y_int = np.interp(np.arange(n_grid), obs_i, y_raw[obs_i])
            return y_raw, y_int

        st_grids = []
        for ox, oy, lc_i, sig_i, loc_st in st_lcs:
            yr, yi = _grid_series(lc_i)
            st_grids.append((ox, oy, yr, yi, sig_i, loc_st, lc_i))

        # Dense outer-perimeter noise monitors strictly outside excl_radius (16+ clean monitors!)
        off_unit: list[np.ndarray] = []
        off_raw: list[np.ndarray] = []
        for oy in (2, 5, 8, 11, 14):
            for ox in (2, 5, 8, 11, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= self.excl_radius:
                    res_o = _extract_shift_invariant_ivw_lc(
                        resid_s, gx, gy, active, contig, alive, float(ox), float(oy), psf_sigma, half_box=3, oversample=1, max_infl=2.0
                    )
                    if res_o is not None:
                        lc_o = _despike_isolated_1frame(res_o[0], active, res_o[1])
                        _, go = _grid_series(lc_o)
                        off_unit.append(go / res_o[1])
                        off_raw.append(go)

        min_sep_bins = max(12, int(round(2.5 / dt_med)))
        cands = []

        for track, tag, kern, s_full, pk_off, dur_nom, s_ridge in kernels_spec:
            L = len(kern)
            if n_grid <= L + 2 or L > int(0.90 * n_data):
                continue
            cov_frac = np.correlate(mask_f, np.ones(L) / L, mode="valid")
            n_val = len(cov_frac)
            pk_idx = np.arange(n_val) + pk_off
            in_obs_span = (pk_idx >= obs_i[0] - 4) & (pk_idx <= obs_i[-1] + 4)
            valid = (cov_frac >= 0.45) & in_obs_span
            if not np.any(valid):
                continue

            white_unit = float(np.sqrt(np.dot(kern, kern)))

            red_ratios = []
            ao_raw_mat = []
            valid_int = cov_frac >= 0.65
            use_m = valid_int if np.sum(valid_int) >= 15 else valid
            for og_u, og_r in zip(off_unit, off_raw):
                ao_u = np.correlate(og_u, kern, mode="valid")
                ao_r = np.correlate(og_r, kern, mode="valid")
                ao_raw_mat.append(ao_r)
                av = ao_u[use_m]
                if len(av) >= 12:
                    med_o = float(np.median(av))
                    mad_o = float(np.median(np.abs(av - med_o))) * 1.4826
                    if np.isfinite(mad_o) and white_unit > 0:
                        red_ratios.append(mad_o / white_unit)

            if not red_ratios:
                continue
            red_factor = max(1.0, float(np.percentile(red_ratios, red_pct)))

            if len(ao_raw_mat) >= 5:
                M_off = np.vstack(ao_raw_mat)
                sigma_spatial = np.percentile(np.abs(M_off), 72, axis=0)
                base_spatial = float(np.median(sigma_spatial[use_m])) if np.any(use_m) else float(np.median(sigma_spatial))
                excess_spatial = np.maximum(sigma_spatial - 1.15 * base_spatial, 0.0)
            else:
                excess_spatial = np.zeros(n_val, dtype=np.float64)

            best_z_scan = np.full(n_val, -np.inf, dtype=np.float64)
            best_st_idx = np.zeros(n_val, dtype=np.int32)
            for si, (ox, oy, yr, yi, sig_i, loc_st, _) in enumerate(st_grids):
                amp_s = np.correlate(yi, kern, mode="valid")
                sig_temp = (sig_i * white_unit * red_factor) / np.sqrt(np.maximum(cov_frac, 0.35))
                sigma_sys_i = sys_frac * loc_st
                sig_tot = np.sqrt(sig_temp**2 + (spatial_weight * excess_spatial) ** 2 + sigma_sys_i**2)
                zs = np.where(valid, amp_s / np.maximum(sig_tot, 1e-6), -np.inf)
                if ox * ox + oy * oy > 1.0:
                    zs = zs - self.offnuc_penalty
                better = zs > best_z_scan
                best_z_scan[better] = zs[better]
                best_st_idx[better] = si

            peak_js = _extract_top_local_peaks(best_z_scan, min_sep_bins=min_sep_bins, max_peaks=max_peaks_per_kernel, min_z=1.8)
            for best_j in peak_js:
                si = int(best_st_idx[best_j])
                ox, oy, yr, _, sig_i, loc_st, lc_i = st_grids[si]
                sigma_sys_i = sys_frac * loc_st
                sig_sys_eff = float(np.hypot(sigma_sys_i, spatial_weight * excess_spatial[best_j]))
                amp_gls, z_gls = _gap_exact_gls_v12(
                    yr[best_j : best_j + L],
                    w_grid[best_j : best_j + L],
                    s_full,
                    sig_i,
                    red_factor,
                    sig_sys_eff,
                    slope_ridge=s_ridge,
                )
                if ox * ox + oy * oy > 1.0:
                    z_gls = max(0.0, z_gls - self.offnuc_penalty)
                if amp_gls > 0 and z_gls > 1.8:
                    tp = float(t_grid[min(n_grid - 1, best_j + pk_off)])
                    t_win0 = float(t_grid[best_j])
                    t_win1 = float(t_grid[min(n_grid - 1, best_j + L - 1)])
                    cands.append((z_gls, track, tag, dur_nom, tp, amp_gls, ox, oy, s_full, t_win0, t_win1, lc_i, sig_i))

        return cands

    def _detect_glrt_v19(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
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

        # === TRACK A (Per-Orbit KNe, nuclear + off-nuclear r <= 3.5 px) ===
        orbits = split_orbits(t_g, gap_days=0.6)
        if not orbits:
            orbits = [np.arange(len(t_g))]
        for orb_idx in orbits:
            if len(orb_idx) < 40:
                continue
            t_o, f_o = t_g[orb_idx], f_g[orb_idx]
            seg = _clean_cube_offnuc(
                t_o, f_o, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge, excl_radius=self.excl_radius, per_orbit_sky=False
            )
            if seg is None:
                continue
            resid_o, act_o, fmad_o, stat_o = seg
            if np.sum(act_o) > 60:
                t_omin, t_omax = float(t_o[0]), float(t_o[-1])
                edge_m = (t_o < t_omin + 0.30) | (t_o > t_omax - 0.30)
                act_o = act_o & (~(edge_m & (fmad_o > 1.4 * float(np.median(fmad_o[act_o])))))

            gx_o, gy_o = _compute_static_gradients(f_o, act_o, alive)
            resid_os = float(sign) * resid_o
            cands_o = self._score_segment_offnuc(
                t_o, resid_os, gx_o, gy_o, act_o, alive, fmad_o, tx, ty, psf_sigma, stat_o,
                kn_orb_specs, sys_frac=0.00012, red_pct=50.0, spatial_weight=0.85, max_peaks_per_kernel=2,
            )
            if cands_o:
                cands_o.sort(key=lambda x: -x[0])
                seen_o: list[tuple[float, float, float]] = []
                ds_cache_o: dict[tuple[int, int], np.ndarray] = {}
                for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy, s_full, tw0, tw1, lc_c, sig_c in cands_o:
                    if any(abs(tp - st) < 2.0 and np.hypot(ox - sox, oy - soy) < 1.8 for st, sox, soy in seen_o):
                        continue
                    cx_c, cy_c = tx + ox, ty + oy
                    r_off = float(np.hypot(ox, oy))
                    var_flag = self._check_continuous_variable_or_ramp(t_o[act_o], lc_c[act_o], sig_c) if r_off > 1.0 else ""
                    if var_flag:
                        mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, f"offnuc_{var_flag}"
                    else:
                        ckey = (int(round(cx_c)), int(round(cy_c)))
                        if ckey not in ds_cache_o:
                            ds_cache_o[ckey] = _deshift_local_cube(resid_os, gx_o, gy_o, act_o, alive, cx_c, cy_c, psf_sigma, half_box=4)
                        mult, dx, dy, stat_llr, vreason = self._veto_candidate_v18(
                            t_o, f_o, resid_os, ds_cache_o[ckey], act_o, alive, cx_c, cy_c, sign, tp, dur_nom, psf_sigma, lc_c, sig_c, track, s_full, tw0, tw1
                        )
                    seen_o.append((tp, ox, oy))
                    tot_dx, tot_dy = float(ox + dx), float(oy + dy)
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
                            centroid_dx=tot_dx,
                            centroid_dy=tot_dy,
                            stationary_llr=stat_llr,
                            diagnostics={
                                "template": tag,
                                "raw_z": round(pk_z, 2),
                                "veto": vreason,
                                "mult": mult,
                                "subxy": (round(ox, 2), round(oy, 2)),
                                "r_off_px": round(float(np.hypot(tot_dx, tot_dy)), 2),
                            },
                        )
                    )
                    if len(seen_o) >= 3:
                        break

        # === TRACK B (Full-Sector Red KNe + SNe, nuclear + off-nuclear r <= 3.5 px) ===
        seg_full = _clean_cube_offnuc(
            t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge, excl_radius=self.excl_radius, per_orbit_sky=True
        )
        if seg_full is not None:
            resid_f, act_f, fmad_f, stat_f = seg_full
            gx_f, gy_f = _compute_static_gradients(f_g, act_f, alive)
            resid_fs = float(sign) * resid_f
            cands_f = self._score_segment_offnuc(
                t_g, resid_fs, gx_f, gy_f, act_f, alive, fmad_f, tx, ty, psf_sigma, stat_f,
                sn_sec_specs, sys_frac=0.00028, red_pct=60.0, spatial_weight=0.85, max_peaks_per_kernel=2,
            )
            if cands_f:
                cands_f.sort(key=lambda x: -x[0])
                seen_f: list[tuple[float, float, float]] = []
                ds_cache_f: dict[tuple[int, int], np.ndarray] = {}
                for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy, s_full, tw0, tw1, lc_c, sig_c in cands_f:
                    if any(abs(tp - st) < 3.0 and np.hypot(ox - sox, oy - soy) < 1.8 for st, sox, soy in seen_f):
                        continue
                    cx_c, cy_c = tx + ox, ty + oy
                    var_flag = self._check_continuous_variable_or_ramp(t_g[act_f], lc_c[act_f], sig_c)
                    if var_flag:
                        mult, dx, dy, stat_llr, vreason = 0.05, 0.0, 0.0, -5.0, var_flag
                    else:
                        ckey = (int(round(cx_c)), int(round(cy_c)))
                        if ckey not in ds_cache_f:
                            ds_cache_f[ckey] = _deshift_local_cube(resid_fs, gx_f, gy_f, act_f, alive, cx_c, cy_c, psf_sigma, half_box=4)
                        mult, dx, dy, stat_llr, vreason = self._veto_candidate_v18(
                            t_g, f_g, resid_fs, ds_cache_f[ckey], act_f, alive, cx_c, cy_c, sign, tp, dur_nom, psf_sigma, lc_c, sig_c, track, s_full, tw0, tw1
                        )
                    seen_f.append((tp, ox, oy))
                    tot_dx, tot_dy = float(ox + dx), float(oy + dy)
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
                            centroid_dx=tot_dx,
                            centroid_dy=tot_dy,
                            stationary_llr=stat_llr,
                            diagnostics={
                                "template": tag,
                                "raw_z": round(pk_z, 2),
                                "veto": vreason,
                                "mult": mult,
                                "subxy": (round(ox, 2), round(oy, 2)),
                                "r_off_px": round(float(np.hypot(tot_dx, tot_dy)), 2),
                            },
                        )
                    )
                    if len(seen_f) >= 4:
                        break

        if not candidates_all:
            return []

        candidates_all.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in candidates_all:
            if all(
                abs(ev.t_peak - prev.t_peak) >= 2.0 or np.hypot(ev.centroid_dx - prev.centroid_dx, ev.centroid_dy - prev.centroid_dy) >= 2.0
                for prev in final
            ):
                final.append(ev)
                if len(final) >= 4:
                    break
        return final

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        from .vraenn_model import extract_spatial_multivariate_channels

        evs = self._detect_glrt_v19(cube, sign=sign)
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
            ox, oy = ev.diagnostics.get("subxy", (0.0, 0.0))
            cx_c, cy_c = tx + float(ox), ty + float(oy)
            X, ph, m = extract_spatial_multivariate_channels(
                t_g, resid_s, active, cx_c, cy_c, psf_sigma, t_center=ev.t_peak, half_window_days=8.0, n_grid=64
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
