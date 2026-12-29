"""v16_clean_dual_glrt: Symmetric Orbit-Aware Sky+Strap Track B + Tightened Shift-Invariant Stencil + Per-Orbit Red-KN + Exact Persistence-Gated 3D Asteroid Veto!

Surgical refinements from v15 Dev-Bench diagnostics:
  1. Symmetric Per-Orbit Sky+Strap Cleaning for Track B: removes the asymmetric off-target-only
     orbit DC subtraction from v15 (which had underestimated inter-orbit target noise on G500_S15
     and G954_S23!), keeping symmetric per-orbit 2D sky poly + column-strap median removal.
  2. Tightened Stencil Gradient Guard (max_infl=1.18): off-center sub-pixel points (+-0.5 px)
     activate ONLY on faint/flat galaxy regions where they never amplify residual focus/gradient
     modes (suppressing G915_S56 and G333_S14 false alarms while keeping sub-pixel KN flux!).
  3. Added per-orbit red-KN kernel `kn_red_orb` (t_decay=3.8d, L=10.4d) directly into Track A
     so red kilonovae inside single orbits achieve full per-orbit SNR (~1.2x red noise).
  4. Strict median-baseline `is_long_persistent` check (fpers > 0.45*fp1 and > 2.5*sig_d above
     far-baseline median) closing the AST_m17.6_v0.67 Track B leak while still protecting long SNe!
  5. Gentle slope_ridge=0.02 on monotonic SN hinges: avoids 2x collinearity loss on real SNe
     without letting residual linear drifts pass.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from ..models import estimate_local_psf_sigma, flux_eps_to_mag
from .base import CandidateEvent, CutoutCube
from .common import split_orbits
from .v9_multipeak_orbit_glrt import _extract_top_local_peaks
from .v12_cpm_subpix_glrt import _clean_segment_v12, _gap_exact_gls_v12
from .v13_shift_inv_cpm_glrt import (
    _compute_static_gradients,
    _deshift_local_cube,
    _extract_shift_invariant_ivw_lc,
)
from .v15_orbit_stitched_glrt import OrbitStitchedGlrtDetectorV15, _despike_isolated_1frame


def _clean_sector_symmetric(
    t_g: np.ndarray,
    f_g: np.ndarray,
    tx: float,
    ty: float,
    alive: np.ndarray,
    n_svd: int = 8,
    ridge: float = 20.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float] | None:
    """Full-sector cleaner with strictly SYMMETRIC per-orbit 2D sky + column-strap subtraction."""
    T, H, W = f_g.shape
    if T < 40:
        return None
    cx, cy = int(round(tx)), int(round(ty))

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
    tgt_static_flux = float(max(0.0, np.max(static_img[cy - 1 : cy + 2, cx - 1 : cx + 2])))

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    dist_target = np.hypot(xx - tx, yy - ty)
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
    diff1 = diff0.copy()
    orbits = split_orbits(t_g, gap_days=0.6)
    if not orbits:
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

    off_alive = alive & (dist_target > 3.2)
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
    return resid, active, frame_mad, tgt_static_flux


def _build_v16_kernels(dt_days: float):
    """Per-orbit KN bank (fast, mid, red_orb) + full-sector red-KN & gently-stabilized SN bank."""
    def _make_kn(tag: str, t_rise: float, t_decay: float, span: float, pad: float):
        n_pad = max(6, int(round(pad / dt_days)))
        n_sig = max(10, int(round(span / dt_days)))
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
        return ("kn_fast", tag, k / max(proj, 1e-9), s_full, pk_off, t_decay, 0.0)

    kn_orb = [
        _make_kn("kn_fast", 0.20, 1.2, 3.2, 1.5),      # L = 6.2d
        _make_kn("kn_mid", 0.45, 2.5, 5.0, 1.8),       # L = 8.6d
        _make_kn("kn_red_orb", 0.65, 3.5, 5.8, 1.5),   # L = 8.8d (fits comfortably inside 11-13d orbits)
    ]

    sn_sec = [
        _make_kn("kn_red", 0.85, 5.0, 9.2, 2.5),       # L = 14.2d (gap-straddling red KNe)
    ]
    for tag, span, pad_pre, pad_post, shape, s_ridge in [
        ("sn_hinge_short", 8.0, 5.0, 0.0, "hinge", 0.02),
        ("sn_hinge_long", 12.0, 7.0, 0.0, "hinge", 0.02),
        ("sn_peak_wide", 12.0, 3.5, 3.5, "peak", 0.0),
        ("sn_plateau_step", 10.0, 4.5, 2.5, "plateau", 0.0),
        ("sn_decay_hinge", 9.0, 0.0, 6.0, "decay_hinge", 0.02),
    ]:
        n_pre = int(round(pad_pre / dt_days))
        n_post = int(round(pad_post / dt_days))
        n_sig = max(12, int(round(span / dt_days)))
        u_s = np.linspace(0.0, 1.0, n_sig)
        if shape == "hinge":
            sig = u_s**1.8
        elif shape == "peak":
            sig = np.where(u_s <= 0.35, (u_s / 0.35) ** 1.6, np.exp(-1.4 * (u_s - 0.35) / 0.65))
        elif shape == "plateau":
            sig = np.clip(u_s / 0.22, 0.0, 1.0)
        else:
            sig = np.exp(-2.8 * u_s)
        L = n_pre + n_sig + n_post
        s_full = np.zeros(L, dtype=np.float64)
        s_full[n_pre : n_pre + n_sig] = sig
        pk_off = n_pre + int(np.argmax(sig))
        t_ax = np.linspace(-1.0, 1.0, L)
        M = np.column_stack([np.ones(L), t_ax])
        if s_ridge > 0:
            R = np.diag([0.0, s_ridge * L / 3.0])
            b = np.linalg.solve(M.T @ M + R, M.T @ s_full)
            k = s_full - M @ b
        else:
            k = s_full - M @ np.linalg.lstsq(M, s_full, rcond=None)[0]
        proj = float(np.dot(k, s_full))
        if proj > 1e-6:
            sn_sec.append(("sn_slow", tag, k / proj, s_full, pk_off, span * 0.5, s_ridge))

    return kn_orb, sn_sec


class CleanDualGlrtDetectorV16(OrbitStitchedGlrtDetectorV15):
    name = "v16_clean_dual_glrt"
    version = "16.3"

    def _clean_cube(self, cube: CutoutCube):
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
        seg = _clean_sector_symmetric(t_g, f_g, tx, ty, alive, n_svd=self.n_svd, ridge=self.ridge)
        if seg is None:
            return None
        resid, active, frame_mad, tgt_st = seg
        psf_sigma = estimate_local_psf_sigma(f_g[active], np.zeros(int(np.sum(active)), dtype=np.int32))
        gx, gy = _compute_static_gradients(f_g, active, alive)
        resid_ds = _deshift_local_cube(resid, gx, gy, active, alive, tx, ty, psf_sigma, half_box=4)
        return t_g, resid_ds, active, frame_mad, psf_sigma, tgt_st

    def _score_segment(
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
        tgt_static_flux: float,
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
            return [], np.zeros(T), 1.0

        # Tightened max_infl=1.18 for off-center stencil points (only activate on flat/faint galaxies!)
        stencil = [(0.0, 0.0, 1.80), (0.50, 0.0, 1.18), (-0.50, 0.0, 1.18), (0.0, 0.50, 1.18), (0.0, -0.50, 1.18)]
        st_lcs: list[tuple[float, float, np.ndarray, float]] = []
        for ox, oy, m_inf in stencil:
            res = _extract_shift_invariant_ivw_lc(
                resid_s, gx, gy, active, contig, alive, tx + ox, ty + oy, psf_sigma, half_box=3, oversample=3, max_infl=m_inf
            )
            if res is not None:
                lc_clean = _despike_isolated_1frame(res[0], active, res[1])
                st_lcs.append((ox, oy, lc_clean, res[1]))
        if not st_lcs:
            return [], np.zeros(T), 1.0
        lc_center, sig_center = st_lcs[0][2], st_lcs[0][3]

        dts = np.diff(t_act)
        dts = dts[(dts > 0) & (dts < 0.2)]
        dt_med = float(np.median(dts)) if len(dts) else 1.0 / 48.0

        t0, t1 = float(t_act[0]), float(t_act[-1])
        n_data = int(round((t1 - t0) / dt_med)) + 1
        if n_data < 35 or n_data > 3000:
            return [], lc_center, sig_center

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
        for ox, oy, lc_i, sig_i in st_lcs:
            yr, yi = _grid_series(lc_i)
            st_grids.append((ox, oy, yr, yi, sig_i))

        off_unit: list[np.ndarray] = []
        off_raw: list[np.ndarray] = []
        for oy in (2, 6, 10, 14):
            for ox in (2, 6, 10, 14):
                if oy < H - 2 and ox < W - 2 and np.hypot(ox - tx, oy - ty) >= 3.8:
                    res_o = _extract_shift_invariant_ivw_lc(
                        resid_s, gx, gy, active, contig, alive, float(ox), float(oy), psf_sigma, half_box=3, oversample=1, max_infl=2.0
                    )
                    if res_o is not None:
                        lc_o = _despike_isolated_1frame(res_o[0], active, res_o[1])
                        _, go = _grid_series(lc_o)
                        off_unit.append(go / res_o[1])
                        off_raw.append(go)

        sigma_sys = sys_frac * tgt_static_flux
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
            for si, (ox, oy, yr, yi, sig_i) in enumerate(st_grids):
                amp_s = np.correlate(yi, kern, mode="valid")
                sig_temp = (sig_i * white_unit * red_factor) / np.sqrt(np.maximum(cov_frac, 0.35))
                sig_tot = np.sqrt(sig_temp**2 + (spatial_weight * excess_spatial) ** 2 + sigma_sys**2)
                zs = np.where(valid, amp_s / np.maximum(sig_tot, 1e-6), -np.inf)
                better = zs > best_z_scan
                best_z_scan[better] = zs[better]
                best_st_idx[better] = si

            peak_js = _extract_top_local_peaks(best_z_scan, min_sep_bins=min_sep_bins, max_peaks=max_peaks_per_kernel, min_z=1.8)
            for best_j in peak_js:
                si = int(best_st_idx[best_j])
                ox, oy, yr, _, sig_i = st_grids[si]
                sig_sys_eff = float(np.hypot(sigma_sys, spatial_weight * excess_spatial[best_j]))
                amp_gls, z_gls = _gap_exact_gls_v12(
                    yr[best_j : best_j + L],
                    w_grid[best_j : best_j + L],
                    s_full,
                    sig_i,
                    red_factor,
                    sig_sys_eff,
                    slope_ridge=s_ridge,
                )
                if amp_gls > 0 and z_gls > 1.8:
                    tp = float(t_grid[min(n_grid - 1, best_j + pk_off)])
                    t_win0 = float(t_grid[best_j])
                    t_win1 = float(t_grid[min(n_grid - 1, best_j + L - 1)])
                    cands.append((z_gls, track, tag, dur_nom, tp, amp_gls, ox, oy, s_full, t_win0, t_win1))

        return cands, lc_center, sig_center

    def _veto_candidate(
        self,
        t_g: np.ndarray,
        resid_raw_s: np.ndarray,
        resid_ds: np.ndarray,
        active: np.ndarray,
        alive: np.ndarray,
        tx: float,
        ty: float,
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
        T, H, W = resid_ds.shape
        cx, cy = int(round(tx)), int(round(ty))

        mf_res = self._matched_filter_2d_image(t_g, resid_ds, active, s_full, t_win0, t_win1)
        if mf_res is None:
            return 0.0, 0.0, 0.0, 0.0, "no_win"
        img_mf, img_sig = mf_res

        y0s, y1s = max(0, cy - 3), min(H, cy + 4)
        x0s, x1s = max(0, cx - 3), min(W, cx + 4)
        patch = img_mf[y0s:y1s, x0s:x1s]
        psig = img_sig[y0s:y1s, x0s:x1s]
        al_p = alive[y0s:y1s, x0s:x1s]
        med_s = float(np.median(psig[al_p])) if np.any(al_p) else 0.5
        w_p = np.where(al_p, 1.0 / (np.maximum(psig, 0.5 * med_s) ** 2), 0.0)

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

        num = np.sum(psfs * (patch * w_p)[None, :, :], axis=(1, 2))
        den = np.maximum(np.sum((psfs**2) * w_p[None, :, :], axis=(1, 2)), 1e-12)
        amps_2d = num / den
        snrs_2d = num / np.sqrt(den)

        best_i = int(np.argmax(snrs_2d))
        best_ox, best_oy = float(ox_f[best_i]), float(oy_f[best_i])
        r_off = float(np.hypot(best_ox, best_oy))

        in_host = np.hypot(ox_f, oy_f) <= 1.25
        i_host = int(np.where(in_host)[0][int(np.argmax(snrs_2d[in_host]))])
        snr_host = float(snrs_2d[i_host])
        amp_host = float(amps_2d[i_host])
        amp_best = float(amps_2d[best_i])

        if snr_host <= 0.5:
            return 0.05, best_ox, best_oy, -5.0, "no_core"

        core3 = img_mf[max(0, cy - 1) : min(H, cy + 2), max(0, cx - 1) : min(W, cx + 2)]
        ring5 = img_mf[max(0, cy - 2) : min(H, cy + 3), max(0, cx - 2) : min(W, cx + 3)]
        core_is_local_peak = float(np.max(core3)) >= 0.85 * float(np.max(ring5))
        if r_off >= 1.8 and amp_best > 2.4 * max(amp_host, 0.1) and (not core_is_local_peak):
            return 0.12, best_ox, best_oy, -3.0, "offset"

        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        rr = np.hypot(xx - (tx + float(ox_f[i_host])), yy - (ty + float(oy_f[i_host])))
        ring_mask = alive & (rr >= 2.5) & (rr <= 4.5)
        ring_med = float(np.median(img_mf[ring_mask])) if np.any(ring_mask) else 0.0
        peak_val = float(np.max(core3))
        if peak_val <= 0 or (ring_med > 0.60 * peak_val and ring_med > 2.0 * med_s):
            return 0.05, float(ox_f[i_host]), float(oy_f[i_host]), -5.0, "diffuse"

        p5_max, p5_min = float(np.max(ring5)), float(np.min(ring5))
        if p5_max > 6.5 * med_s and (-p5_min) > 0.80 * p5_max and float(np.sum(ring5)) < 0.10 * float(np.sum(np.abs(ring5))):
            return 0.10, float(ox_f[i_host]), float(oy_f[i_host]), -4.0, "dipole"

        m_search = active & (np.abs(t_g - t_peak) <= max(dur_nom, 2.0))
        if np.sum(m_search) < 5:
            return 0.0, float(ox_f[i_host]), float(oy_f[i_host]), 0.0, "no_data"
        idx_s = np.where(m_search)[0]
        lc_s = uniform_filter1d(lc_tgt[idx_s], size=min(10, max(3, len(idx_s) // 4)), mode="nearest")
        t_c = float(t_g[idx_s[int(np.argmax(lc_s))]])
        m_out = active & (np.abs(t_g - t_c) > max(1.8 * dur_nom, 3.0))

        # STRICT median-baseline persistence check (2.8-6.5d protects sector-edge SNe!)
        is_long_persistent = False
        if track == "sn_slow":
            m_pk1 = active & (np.abs(t_g - t_c) <= 1.0)
            m_pers = active & (np.abs(t_g - t_c) >= 2.8) & (np.abs(t_g - t_c) <= 6.5)
            m_far_b = active & (np.abs(t_g - t_c) > 8.5)
            if np.sum(m_pk1) >= 4 and np.sum(m_pers) >= 15 and np.sum(m_far_b) >= 15:
                b0 = float(np.median(lc_tgt[m_far_b]))
                fp1 = float(np.median(lc_tgt[m_pk1])) - b0
                fpers = float(np.median(lc_tgt[m_pers])) - b0
                if fp1 > 3.0 * tgt_sigma_diff and fpers > 0.45 * fp1 and fpers > 2.5 * tgt_sigma_diff:
                    is_long_persistent = True

        # 2. Persistence-Gated 3D Asteroid Veto (+-7.5d window catches slow 0.35-0.75 px/d asteroids!)
        stat_llr = 0.0
        m_loc = active & (np.abs(t_g - t_c) <= 7.5)
        if np.sum(m_loc) >= 15 and (not is_long_persistent):
            idx_loc = np.where(m_loc)[0]
            stride = max(1, len(idx_loc) // 65)
            idx_loc = idx_loc[::stride]
            t_loc = t_g[idx_loc] - t_c

            y0, y1 = max(0, cy - 5), min(H, cy + 6)
            x0, x1 = max(0, cx - 5), min(W, cx + 6)
            sc = resid_raw_s[idx_loc, y0:y1, x0:x1].copy()
            if np.sum(m_out) >= 12:
                sc -= np.median(resid_raw_s[m_out, y0:y1, x0:x1], axis=0)[None, :, :]
            sy, sx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
            t_act = t_g[active]
            ctg_a = np.diff(t_act) < 0.15
            if np.sum(ctg_a) >= 10:
                pix_sig = np.median(np.abs(np.diff(resid_raw_s[active, y0:y1, x0:x1], axis=0)[ctg_a]), axis=0) * 1.4826 / np.sqrt(2.0)
            else:
                pix_sig = np.median(np.abs(np.diff(resid_raw_s[active, y0:y1, x0:x1], axis=0)), axis=0) * 1.4826 / np.sqrt(2.0)
            med_p = float(np.median(pix_sig[alive[y0:y1, x0:x1]])) if np.any(alive[y0:y1, x0:x1]) else 0.5
            pix_sig = np.maximum(pix_sig, 0.5 * med_p)
            inv_var = np.where(alive[y0:y1, x0:x1], 1.0 / (pix_sig**2), 0.0)

            cx_f = tx
            cy_f = ty
            p_st = (1.0 + ((sx - cx_f) ** 2 + (sy - cy_f) ** 2) / (alpha**2)) ** (-3.2)
            p_st /= max(float(np.sum(p_st)), 1e-9)
            p_st_w = p_st * inv_var
            amp_st_t = np.sum(sc * p_st_w[None, :, :], axis=(1, 2)) / max(float(np.sum(p_st * p_st_w)), 1e-9)
            sc_nostat = sc - np.maximum(amp_st_t, 0.0)[:, None, None] * p_st[None, :, :]
            sc_nostat = sc_nostat - np.median(sc_nostat, axis=0, keepdims=True)
            r_sub = np.hypot(sx - cx_f, sy - cy_f)
            outer_m = (r_sub >= 1.9) & (r_sub <= 5.5)

            w_st = np.exp(-0.5 * (t_loc / 0.8) ** 2)
            T_st = w_st[:, None, None] * p_st[None, :, :]
            snr_stat = float(np.sum(sc * T_st * inv_var[None, :, :])) / np.sqrt(
                max(float(np.sum((T_st**2) * inv_var[None, :, :])), 1e-9)
            )

            best_outer_snr = -1e9
            for speed in (0.35, 0.55, 0.85, 1.30, 1.95):
                for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
                    vx, vy = speed * np.cos(ang), speed * np.sin(ang)
                    xt = cx_f + vx * t_loc
                    yt = cy_f + vy * t_loc
                    r_t = np.hypot(xt - cx_f, yt - cy_f)
                    in_outer = (r_t >= 1.9) & (xt >= x0 + 0.5) & (xt <= x1 - 1.5) & (yt >= y0 + 0.5) & (yt <= y1 - 1.5)
                    if np.sum(in_outer) < 4:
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
            if best_outer_snr > 4.8 and best_outer_snr > 0.28 * max(snr_stat, 1.0):
                return 0.05, float(ox_f[i_host]), float(oy_f[i_host]), stat_llr, "asteroid"

        # 3. Peak-Frame M-Dwarf Flare Duration Veto
        m_spike = active & (np.abs(t_g - t_c) <= 0.35)
        m_far = active & (np.abs(t_g - t_c) > 4.0)
        if np.sum(m_spike) >= 3:
            base_far = float(np.median(lc_tgt[m_far])) if np.sum(m_far) >= 12 else float(np.median(lc_tgt[active]))
            idx_sp = np.where(m_spike)[0]
            t_sp = float(t_g[idx_sp[int(np.argmax(lc_tgt[idx_sp]))]])
            m_very_core = active & (np.abs(t_g - t_sp) <= 0.10)
            m_wing = active & (np.abs(t_g - t_sp) >= 0.25) & (np.abs(t_g - t_sp) <= 2.0)
            if np.sum(m_very_core) >= 1 and np.sum(m_wing) >= 6:
                f_peak = float(np.max(lc_tgt[m_very_core])) - base_far
                f_wing_med = float(np.median(lc_tgt[m_wing])) - base_far
                f_wing_p75 = float(np.percentile(lc_tgt[m_wing], 75)) - base_far
                if f_peak > 4.5 * tgt_sigma_diff and f_wing_med < 0.08 * f_peak and f_wing_p75 < 0.20 * f_peak:
                    return 0.05, float(ox_f[i_host]), float(oy_f[i_host]), stat_llr, "flare"

        # 4. Pure orbit-step discontinuity veto (Track B only)
        if track == "sn_slow":
            t_a = t_g[active]
            y_act = lc_tgt[active]
            gaps = np.where(np.diff(t_a) > 0.6)[0]
            if len(gaps) > 0:
                parts = [p for p in np.split(np.arange(len(t_a)), gaps + 1) if len(p) >= 20]
                if len(parts) >= 2:
                    orb_idx = int(np.argmin([abs(0.5 * (t_a[p[0]] + t_a[p[-1]]) - t_c) for p in parts]))
                    p = parts[orb_idx]
                    y_orb = uniform_filter1d(y_act[p], size=min(24, max(5, len(p) // 6)), mode="nearest")
                    intra_range = float(np.percentile(y_orb, 92) - np.percentile(y_orb, 10))
                    meds = [float(np.median(y_act[q])) for q in parts]
                    inter_jump = float(max(meds) - min(meds))
                    if inter_jump > 3.0 * tgt_sigma_diff and intra_range < 0.22 * inter_jump:
                        return 0.15, float(ox_f[i_host]), float(oy_f[i_host]), stat_llr, "orbit_step"

        return 1.0, float(ox_f[i_host]), float(oy_f[i_host]), stat_llr, "pass"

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

        kn_orb_specs, sn_sec_specs = _build_v16_kernels(dt_med)
        candidates_all: list[CandidateEvent] = []

        # === TRACK A (Per-Orbit KNe: fast, mid, red_orb) ===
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
                t_o,
                resid_os,
                gx_o,
                gy_o,
                act_o,
                alive,
                fmad_o,
                tx,
                ty,
                psf_sigma,
                tgt_st_o,
                kn_orb_specs,
                sys_frac=0.00012,
                red_pct=50.0,
                spatial_weight=0.85,
                max_peaks_per_kernel=2,
            )
            if cands_o:
                resid_o_ds = _deshift_local_cube(resid_os, gx_o, gy_o, act_o, alive, tx, ty, psf_sigma, half_box=4)
                cands_o.sort(key=lambda x: -x[0])
                seen_o: list[float] = []
                for pk_z, track, tag, dur_nom, tp, pk_amp, ox, oy, s_full, tw0, tw1 in cands_o:
                    if any(abs(tp - st) < 2.0 for st in seen_o):
                        continue
                    mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                        t_o, resid_os, resid_o_ds, act_o, alive, tx, ty, tp, dur_nom, psf_sigma, lc_o, sig_o, track, s_full, tw0, tw1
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
                t_g,
                resid_fs,
                gx_f,
                gy_f,
                act_f,
                alive,
                fmad_f,
                tx,
                ty,
                psf_sigma,
                tgt_st_f,
                sn_sec_specs,
                sys_frac=0.00028,
                red_pct=60.0,
                spatial_weight=0.85,
                max_peaks_per_kernel=2,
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
                        mult, dx, dy, stat_llr, vreason = self._veto_candidate(
                            t_g, resid_fs, resid_f_ds, act_f, alive, tx, ty, tp, dur_nom, psf_sigma, lc_f, sig_f, track, s_full, tw0, tw1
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
