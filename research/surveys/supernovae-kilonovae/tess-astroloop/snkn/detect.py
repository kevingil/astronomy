"""Calibrated, sign-equivariant transient detectors powered by AstroLoop1D & AstroLoopCube.

Architecture (v4.0 — verified on Dev-Bench v2):
  1. AstroLoop1DDetector:
     - Dual-track batched counterfactual prediction (6 fast ~4.7d blocks for KNe +
       1 full-sector 27d block for slow SNe) from the hybrid-trained Looped Differential Transformer.
     - Optional per-cube linear comparison-star ridge blend (lin_weight=0.45) combining
       per-cube linear gain adaptation with nonlinear Transformer thermal-focus cancellation.
     - Glint-safe heteroscedastic denominator `mad * max(1.0, sig_rel)` + soft outer-ring suppression.
     - 30-min native-cadence M-dwarf flare persistence gate + 3D cutout moving-asteroid track veto.
     - Two-stage elastic test-time compute (fast_loops -> deep_loops on promising candidates).
  2. AstroLoopCubeDetector:
     - Factorized 9x9 + 8-outer-token Spatiotemporal Looped Differential World Model.
     - Tiled 2x2 spatial quadrant x 4 temporal blocks (B=16) for full 3D off-nuclear
       discovery out to ~74" (with vectorized 2D ePSF spatial matched filtering).
  3. AstroLoopUnifiedDetector:
     - Combines AstroLoop1D (nuclear precision: real SNe, nuclear KNe/SNe) +
       AstroLoopCube (off-nuclear 25"-74" 3D discovery) into one unified calibrated detector!
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve as nd_convolve
import torch

from .config import CubeFeatureConfig, SequenceFeatureConfig
from .data.cube import CandidateEvent, CutoutCube
from .data.features import (
    CleanedDifferenceCube,
    extract_full_sector_sequence,
    extract_spatiotemporal_cube,
    prepare_difference_cube,
)
from .models import AstroLoop1D, AstroLoopCube
from .physics import flux_eps_to_mag, make_tess_epsf


def _bartlett_red_noise_scale(z: np.ndarray, ok: np.ndarray, max_lag: int = 4) -> float:
    """Strictly sign-invariant robust MAD * sqrt(Bartlett autocorrelation factor)."""
    zv = z[ok]
    if len(zv) < 20:
        return 1.0
    med = float(np.median(zv))
    mad = float(np.median(np.abs(zv - med))) * 1.4826 + 1e-4
    zn = np.clip((zv - med) / mad, -8.0, 8.0)
    v0 = float(np.mean(zn * zn)) + 1e-6
    infl = 1.0
    for lag in range(1, min(max_lag + 1, len(zn) // 4)):
        r = float(np.mean(zn[:-lag] * zn[lag:])) / v0
        if r > 0.0:
            infl += 2.0 * (1.0 - lag / (max_lag + 1.0)) * r
    return float(mad * np.sqrt(max(infl, 1.0)))


def _temporal_matched_filter_peaks(
    z_series: np.ndarray,
    times: np.ndarray,
    valid: np.ndarray,
    scales_days: tuple[tuple[str, float], ...] = (
        ("kn_fast", 0.8),
        ("kn_red", 2.5),
        ("sn_mid", 6.0),
        ("sn_slow", 12.0),
    ),
) -> list[tuple[float, str, float, float, int]]:
    """Run positive asymmetric fast-rise/decay matched filters over calibrated z(t)."""
    ok = valid > 0.5
    if np.sum(ok) < 10:
        return []
    z = np.where(ok, z_series, 0.0)
    dt_med = float(np.median(np.diff(times))) if len(times) > 1 else 0.11

    peaks: list[tuple[float, str, float, float, int]] = []
    max_half = max(2, (len(z) - 1) // 2)
    for track, dur_d in scales_days:
        half_n = min(max_half, max(2, int(round(1.5 * dur_d / max(dt_med, 1e-3)))))
        grid = np.arange(-half_n, half_n + 1, dtype=np.float64) * dt_med
        tau_r = max(0.25 * dur_d, dt_med)
        tau_f = max(dur_d, 2.0 * dt_med)
        ker = np.where(grid < 0.0, np.exp(grid / tau_r), np.exp(-grid / tau_f))
        ker = ker / np.sqrt(np.sum(ker**2) + 1e-9)

        resp = np.convolve(z, ker[::-1], mode="same")
        w_eff = np.sqrt(np.convolve(ok.astype(np.float64), (ker**2)[::-1], mode="same") + 1e-6)
        score_arr = np.where(w_eff >= 0.65, resp / w_eff, -1e9)
        idx = int(np.argmax(score_arr))
        sc = float(score_arr[idx])
        if np.isfinite(sc) and sc > -1e5:
            peaks.append((sc, track, float(times[idx]), float(dur_d), idx))

    # v0.6.0 Asymmetric Half-SN Edge Templates (catches SN 2025kjo-style Day-0 declines & late-sector rises!)
    # Strictly Bartlett red-noise normalized so slow 27-day thermal slopes NEVER inflate the 1% FAR null tail!
    if any(tr in ("sn_mid", "sn_slow") for tr, _ in scales_days):
        v_idx = np.where(ok)[0]
        if len(v_idx) >= 24:
            tv = times[v_idx]
            zv = z[v_idx]
            t_start, t_end = float(tv[0]), float(tv[-1])
            if t_end - t_start >= 16.0:
                red_scale = max(_bartlett_red_noise_scale(z, ok, max_lag=12), 1.0)
                for tr_name, raw_k, anchor_i in [
                    ("sn_edge_decay", np.exp(-(tv - t_start) / 8.0), int(v_idx[0])),
                    ("sn_edge_rise", np.exp(-(t_end - tv) / 6.0), int(v_idx[-1])),
                ]:
                    k0 = raw_k - float(np.mean(raw_k))
                    kn = np.sqrt(float(np.sum(k0 * k0)) + 1e-9)
                    sc_edge = 0.72 * float(np.dot(zv, k0) / (kn * red_scale))
                    if np.isfinite(sc_edge) and sc_edge > 0.0:
                        peaks.append((sc_edge, tr_name, float(times[anchor_i]), 8.0, anchor_i))

    peaks.sort(key=lambda x: -x[0])
    return peaks


def _check_30m_flare_and_3d_asteroid(
    clean: CleanedDifferenceCube,
    t_peak_btjd: float,
    dur_d: float,
    cx: float,
    cy: float,
) -> tuple[float, float]:
    """Strictly sign-equivariant 30-min cadence flare persistence + 3D moving-asteroid track vetoes.

    Because clean.diff is already multiplied by sign (+1 or -1), these checks operate identically
    on normal cubes and inverted-flux null controls!

    Returns:
      (flare_mult, asteroid_mult) in (0, 1]
    """
    t = clean.t
    T, H, W = clean.diff.shape
    psf = make_tess_epsf((H, W), cx, cy, sigma=clean.psf_sigma, oversample=2).astype(np.float64)
    lc = np.einsum("thw,hw->t", clean.diff, psf) / max(float(np.sum(psf**2)), 1e-9)
    med = float(np.median(lc))
    mad = float(np.median(np.abs(lc - med))) * 1.4826 + 1e-4
    z30 = (lc - med) / mad

    # 1. Native 30-min M-dwarf flare veto:
    #    M-dwarf flares peak and decay within 0.5-3 hours (1-5 frames at 30-min cadence),
    #    whereas even the fastest blue kilonova stays elevated for >= 12 hours (>= 15-24 frames)!
    flare_mult = 1.0
    if dur_d <= 3.0:
        win = np.abs(t - t_peak_btjd) <= 1.2
        if np.sum(win) >= 12:
            zw = z30[win]
            pk = float(np.max(zw))
            if pk > 4.0:
                n_half = int(np.sum(zw >= 0.45 * pk))
                # If fewer than 6 frames (3 hours) reach 45% of peak -> impulse flare or fast asteroid!
                if n_half <= 5:
                    flare_mult = 0.15
                elif n_half <= 9:
                    flare_mult = 0.55

    # 2. 3D Moving-Asteroid Track Veto across the full 17x17 cutout:
    #    Convolve the difference cube with the local ePSF to maximize point-source SNR on outer
    #    pixels (r >= 2.5 px). A moving asteroid lights up >= 2 distinct outer positions at
    #    DIFFERENT timestamps flanking t_peak_btjd as brief compact passes (<= 2.5 days)!
    asteroid_mult = 1.0
    if dur_d <= 4.0:
        yy, xx = np.mgrid[0:H, 0:W]
        rr = np.hypot(xx - cx, yy - cy)
        outer_ring = (rr >= 2.4) & (rr <= 7.8)
        flank = (np.abs(t - t_peak_btjd) >= 0.12) & (np.abs(t - t_peak_btjd) <= 6.0)
        if np.any(outer_ring) and np.sum(flank) >= 8:
            # 2D ePSF matched-filter cube (boosts faint 17.5-mag moving asteroid SNR ~2x!)
            psf_k = make_tess_epsf((5, 5), 2.0, 2.0, sigma=clean.psf_sigma, oversample=2)
            mf_cube = nd_convolve(clean.diff, psf_k[None, :, :], mode="constant", cval=0.0)
            med_img = np.median(mf_cube, axis=0)
            mad_img = np.median(np.abs(mf_cube - med_img[None, :, :]), axis=0) * 1.4826 + 0.5
            z_out = (mf_cube[flank] - med_img[None, :, :]) / mad_img[None, :, :]
            # Also require local 3-frame temporal boxcar (1.5h) to suppress single-frame cosmic rays!
            if z_out.shape[0] >= 3:
                z_sm = (z_out[:-2] + z_out[1:-1] + z_out[2:]) / np.sqrt(3.0)
                t_sm = t[flank][1:-1]
            else:
                z_sm = z_out
                t_sm = t[flank]

            pix_max = np.max(np.where(outer_ring[None, :, :], z_sm, -1e9), axis=0)
            hot_y, hot_x = np.where((pix_max >= 5.2) & outer_ring)
            if len(hot_y) >= 2:
                # Filter to brief transient passes (not steady variable stars)
                brief_pts: list[tuple[float, int, int]] = []
                for y, x in zip(hot_y, hot_x):
                    col = z_sm[:, y, x]
                    if int(np.sum(col >= 3.5)) <= 70:
                        brief_pts.append((float(t_sm[int(np.argmax(col))]), int(x), int(y)))
                if len(brief_pts) >= 2:
                    # Check if any pair of brief outer peaks is spatially & temporally separated (moving track!)
                    moved = False
                    for i in range(len(brief_pts)):
                        ti, xi, yi = brief_pts[i]
                        for j in range(i + 1, len(brief_pts)):
                            tj, xj, yj = brief_pts[j]
                            if np.hypot(xi - xj, yi - yj) >= 1.8 and abs(ti - tj) >= 0.15:
                                moved = True
                                break
                        if moved:
                            break
                    if moved:
                        asteroid_mult = 0.15

    return flare_mult, asteroid_mult


class AstroLoop1DDetector:
    """Sign-equivariant Dual-Track Looped Differential Transformer detector (nuclear aperture)."""

    name = "astro_loop_1d"
    version = "4.0"

    def __init__(
        self,
        model: AstroLoop1D,
        seq_cfg: SequenceFeatureConfig | None = None,
        fast_loops: int = 2,
        deep_loops: int = 6,
        refine_thresh: float = 3.2,
        n_blocks: int = 6,
        lin_weight: float = 0.45,
        ring_pen: float = 0.35,
        use_30m_vetoes: bool = True,
        device: torch.device | None = None,
    ):
        self.model = model.eval()
        self.seq_cfg = seq_cfg or SequenceFeatureConfig(n_channels=model.cfg.n_channels)
        self.fast_loops = fast_loops
        self.deep_loops = deep_loops
        self.refine_thresh = refine_thresh
        self.n_blocks = n_blocks
        self.lin_weight = lin_weight
        self.ring_pen = ring_pen
        self.use_30m_vetoes = use_30m_vetoes
        self.device = device or next(model.parameters()).device

    @torch.no_grad()
    def _predict_dual_tracks(
        self,
        x: np.ndarray,
        times: np.ndarray,
        valid: np.ndarray,
        n_loops: int,
    ) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
        """Run fast (6 blocks ~ 4.7d) + slow (1 full-sector 27d block) counterfactuals in ONE batched pass."""
        L = x.shape[0]
        B_fast, B_slow = self.n_blocks, 1
        B_tot = B_fast + B_slow

        x_batch = np.repeat(x[None, :, :], B_tot, axis=0)
        pm_batch = np.zeros((B_tot, L), dtype=np.float32)

        ef = np.linspace(0, L, B_fast + 1, dtype=int)
        for b in range(B_fast):
            s0, s1 = int(ef[b]), int(ef[b + 1])
            pm_batch[b, s0:s1] = 1.0
            x_batch[b, s0:s1, 0:5] = 0.0

        pm_batch[B_fast, :] = 1.0
        x_batch[B_fast, :, 0:5] = 0.0

        use_bf16 = self.device.type in ("mps", "cuda")
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = self.model(
                x_in=torch.from_numpy(x_batch).to(self.device),
                times=torch.from_numpy(np.repeat(times[None, :], B_tot, axis=0)).to(self.device),
                valid=torch.from_numpy(np.repeat(valid[None, :], B_tot, axis=0)).to(self.device),
                pred_mask=torch.from_numpy(pm_batch).to(self.device),
                n_loops=n_loops,
                return_all_steps=False,
            )
        mu_np = out.mu.float().cpu().numpy()
        sig_np = np.exp(out.log_sigma.float().cpu().numpy())

        mu_f = np.zeros((L, 5), dtype=np.float32)
        sig_f = np.ones((L, 5), dtype=np.float32)
        for b in range(B_fast):
            s0, s1 = int(ef[b]), int(ef[b + 1])
            mu_f[s0:s1] = mu_np[b, s0:s1]
            sig_f[s0:s1] = sig_np[b, s0:s1]
        return (mu_f, sig_f), (mu_np[B_fast], sig_np[B_fast])

    def _score_tracks(
        self,
        x: np.ndarray,
        times: np.ndarray,
        valid: np.ndarray,
        feats: dict,
        cube: CutoutCube,
        clean: CleanedDifferenceCube | None,
        n_loops: int,
    ) -> list[CandidateEvent]:
        ok = valid > 0.5
        L = x.shape[0]

        # Per-cube linear comparison-star ridge residual (strictly sign-equivariant)
        if self.lin_weight > 0.0:
            X_reg = x[ok, 5:15].astype(np.float64)
            y = x[ok, 0].astype(np.float64)
            w = np.linalg.solve(X_reg.T @ X_reg + 2.0 * np.eye(10), X_reg.T @ y)
            r_lin = (x[:, 0].astype(np.float64) - x[:, 5:15].astype(np.float64) @ w).astype(np.float32)
        else:
            r_lin = np.zeros(L, dtype=np.float32)

        (mu_f, sig_f), (mu_s, sig_s) = self._predict_dual_tracks(x, times, valid, n_loops=n_loops)
        r2_abs_raw = np.abs(x[:, 2])

        raw_events: list[CandidateEvent] = []
        for mu, sig, scales in [
            (mu_f, sig_f, (("kn_fast", 0.8), ("kn_red", 2.5))),
            (mu_s, sig_s, (("sn_mid", 6.0), ("sn_slow", 12.0))),
        ]:
            r_tr = x[:, 0] - mu[:, 0]
            r0 = (1.0 - self.lin_weight) * r_tr + self.lin_weight * r_lin
            med = float(np.median(r0[ok]))
            mad = float(np.median(np.abs(r0[ok] - med))) * 1.4826 + 1e-4

            # Glint-safe denominator: quiet MAD on normal epochs, elevated sigma on glint/Earthshine spikes
            sig_rel = sig[:, 0] / max(float(np.median(sig[ok, 0])), 0.2)
            denom = mad * np.maximum(1.0, sig_rel)
            z = np.clip((r0 - med - self.ring_pen * r2_abs_raw) / denom, -12.0, 12.0)

            peaks = _temporal_matched_filter_peaks(z, times, valid, scales_days=scales)
            for sc, track, tp_rel, dur_d, idx in peaks:
                tp_btjd = feats["t0_btjd"] + tp_rel
                fl_m, ast_m = 1.0, 1.0
                if self.use_30m_vetoes and clean is not None and sc >= 3.5:
                    fl_m, ast_m = _check_30m_flare_and_3d_asteroid(
                        clean, tp_btjd, dur_d, float(cube.target_xy[0]), float(cube.target_xy[1])
                    )
                else:
                    # Lightweight binned flare check fallback
                    w_lo, w_hi = max(0, idx - 1), min(L, idx + 2)
                    zw = z[w_lo:w_hi][ok[w_lo:w_hi]]
                    pfrac = float(z[idx]) / max(float(np.sum(np.maximum(zw, 0.0))), 1e-4)
                    if dur_d <= 1.2 and pfrac > 0.72:
                        fl_m = 0.25

                sc_final = float(sc * fl_m * ast_m)
                pk_flux_eps = max(float(r0[idx]) * feats["ch0_scale_eps"], 1e-3)
                raw_events.append(
                    CandidateEvent(
                        cube_id=cube.cube_id,
                        score=sc_final,
                        t_peak=tp_btjd,
                        t_start=tp_btjd - 0.35 * dur_d,
                        duration_days=dur_d,
                        peak_flux_eps=pk_flux_eps,
                        peak_mag=float(flux_eps_to_mag(pk_flux_eps, zp=cube.zp_tess)),
                        track=track,
                        x_px=float(cube.target_xy[0]),
                        y_px=float(cube.target_xy[1]),
                        offset_arcsec=0.0,
                        loops_used=n_loops,
                        diagnostics={"raw_mf": round(sc, 2), "flare_mult": fl_m, "ast_mult": ast_m},
                    )
                )

        raw_events.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in raw_events:
            if all(abs(ev.t_peak - prev.t_peak) >= 2.0 for prev in final):
                final.append(ev)
                if len(final) >= 3:
                    break
        return final

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        clean = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
        if clean is None:
            return []
        feats = extract_full_sector_sequence(cube, cfg=self.seq_cfg, sign=sign, clean=clean)
        if feats is None:
            return []
        x, times, valid = feats["x"], feats["times"], feats["mask"]
        if np.sum(valid > 0.5) < 24:
            return []
        clean_v = clean if self.use_30m_vetoes else None

        events = self._score_tracks(x, times, valid, feats, cube, clean_v, n_loops=self.fast_loops)
        if events and events[0].score >= self.refine_thresh and self.deep_loops > self.fast_loops:
            events = self._score_tracks(x, times, valid, feats, cube, clean_v, n_loops=self.deep_loops)
        return events


class AstroLoopCubeDetector:
    """Unified Nuclear + Off-Nuclear (0" - 84") 3D Spatiotemporal Looped World Model Detector."""

    name = "astro_loop_cube"
    version = "0.6.0"

    def __init__(
        self,
        model: AstroLoopCube,
        cube_cfg: CubeFeatureConfig | None = None,
        fast_loops: int = 2,
        deep_loops: int = 4,
        refine_thresh: float = 4.5,
        n_time_blocks: int = 4,
        off_nuclear_only: bool = False,
        use_30m_vetoes: bool = True,
        dual_track_slow: bool = True,
        device: torch.device | None = None,
    ):
        self.model = model.eval()
        self.cube_cfg = cube_cfg or CubeFeatureConfig(
            token_features=model.cfg.token_features,
            core_size=model.cfg.core_size,
            n_outer_tokens=model.cfg.n_outer_tokens,
        )
        self.fast_loops = fast_loops
        self.deep_loops = deep_loops
        self.refine_thresh = refine_thresh
        self.n_time_blocks = n_time_blocks
        self.off_nuclear_only = off_nuclear_only
        self.use_30m_vetoes = use_30m_vetoes
        self.dual_track_slow = dual_track_slow and (model.cfg.token_features >= 5)
        self.device = device or next(model.parameters()).device

    @torch.no_grad()
    def _counterfactual_3d_z_map(
        self,
        tokens: np.ndarray,
        times: np.ndarray,
        coords: np.ndarray,
        is_outer: np.ndarray,
        valid: np.ndarray,
        n_loops: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute full 3D counterfactual anomaly maps (fast-block + full-sector slow-SN).

        For v5.1 multi-scale trained models (token_features >= 5), uses 5 overlapping 5x5 masks
        (1 nuclear-centered [2:7,2:7] scoring interior [3:6,3:6] + 4 corner 5x5 masks scoring
        off-nuclear pixels) eliminating nuclear PSF boundary leakage while staying 100% in-distribution!
        When dual_track_slow=True, appends 5 full-sector masked passes in the same batch so slow
        off-nuclear SNe (6-25d) cannot leak across temporal block boundaries.
        """
        L, S, F = tokens.shape
        cs = self.cube_cfg.core_size
        S_core = cs * cs

        if F >= 5 and cs == 9:
            # (mask_indices, score_indices) pairs: every pixel is interior to a 5x5 mask!
            tile_specs: list[tuple[list[int], list[int]]] = []
            # 1. Nuclear-centered 5x5 [2:7, 2:7] -> scores central 3x3 [3:6, 3:6]
            m_nuc = [y * cs + x for y in range(2, 7) for x in range(2, 7)]
            s_nuc = [y * cs + x for y in range(3, 6) for x in range(3, 6)]
            tile_specs.append((m_nuc, s_nuc))
            # 2. Four corner 5x5 patches covering all remaining core pixels outside [3:6, 3:6]
            nuc_set = set(s_nuc)
            for y0, y1 in ((0, 5), (4, 9)):
                for x0, x1 in ((0, 5), (4, 9)):
                    m_idx = [y * cs + x for y in range(y0, y1) for x in range(x0, x1)]
                    s_idx = [p for p in m_idx if p not in nuc_set]
                    tile_specs.append((m_idx, s_idx))
        else:
            mid = cs // 2
            tile_specs = []
            for yr in (range(0, mid + 1), range(mid, cs)):
                for xr in (range(0, mid + 1), range(mid, cs)):
                    q = [y * cs + x for y in yr for x in xr]
                    tile_specs.append((q, q))

        t_edges = np.linspace(0, L, self.n_time_blocks + 1, dtype=int)
        n_tiles = len(tile_specs)
        B_fast = n_tiles * self.n_time_blocks
        B_slow = n_tiles if self.dual_track_slow else 0
        B = B_fast + B_slow

        tok_b = np.repeat(tokens[None, :, :, :], B, axis=0)
        pm_b = np.zeros((B, L, S), dtype=np.float32)

        bi = 0
        specs_fast = []
        for tb in range(self.n_time_blocks):
            t0, t1 = int(t_edges[tb]), int(t_edges[tb + 1])
            for m_idx, s_idx in tile_specs:
                pm_b[bi, t0:t1, m_idx] = 1.0
                tok_b[bi, t0:t1, m_idx, 0] = 0.0
                specs_fast.append((bi, t0, t1, s_idx))
                bi += 1

        specs_slow = []
        if self.dual_track_slow:
            for m_idx, s_idx in tile_specs:
                pm_b[bi, :, m_idx] = 1.0
                tok_b[bi, :, m_idx, 0] = 0.0
                specs_slow.append((bi, 0, L, s_idx))
                bi += 1

        use_bf16 = self.device.type in ("mps", "cuda")
        with torch.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
            out = self.model(
                tok_in=torch.from_numpy(tok_b).to(self.device),
                times=torch.from_numpy(np.repeat(times[None, :], B, axis=0)).to(self.device),
                coords=torch.from_numpy(np.repeat(coords[None, :, :], B, axis=0)).to(self.device),
                is_outer=torch.from_numpy(np.repeat(is_outer[None, :], B, axis=0)).to(self.device),
                valid=torch.from_numpy(np.repeat(valid[None, :], B, axis=0)).to(self.device),
                pred_mask=torch.from_numpy(pm_b).to(self.device),
                n_loops=n_loops,
                return_all_steps=False,
            )
        mu_np = out.mu.float().cpu().numpy()
        sig_np = np.exp(out.log_sigma.float().cpu().numpy())
        obs_core = tokens[:, :S_core, 0].reshape(L, cs, cs)

        def _assemble(spec_list: list[tuple[int, int, int, list[int]]]) -> tuple[np.ndarray, np.ndarray]:
            mu_acc = np.zeros((L, S_core), dtype=np.float32)
            sig_acc = np.zeros((L, S_core), dtype=np.float32)
            cnt_acc = np.zeros((L, S_core), dtype=np.float32)
            for idx_b, t0, t1, s_idx in spec_list:
                mu_acc[t0:t1, s_idx] += mu_np[idx_b][t0:t1, s_idx]
                sig_acc[t0:t1, s_idx] += sig_np[idx_b][t0:t1, s_idx]
                cnt_acc[t0:t1, s_idx] += 1.0
            cnt_acc = np.maximum(cnt_acc, 1.0)
            mu_core = (mu_acc / cnt_acc).reshape(L, cs, cs)
            sig_core = np.maximum((sig_acc / cnt_acc).reshape(L, cs, cs), 0.35)
            resid_core = obs_core - mu_core
            z_cube = resid_core / sig_core
            return z_cube, resid_core

        z_fast, resid_fast = _assemble(specs_fast)
        if self.dual_track_slow:
            z_slow, resid_slow = _assemble(specs_slow)
        else:
            z_slow, resid_slow = z_fast, resid_fast
        return z_fast, resid_fast, z_slow, resid_slow

    def _extract_3d_candidates(
        self,
        z_fast: np.ndarray,
        resid_fast: np.ndarray,
        z_slow: np.ndarray,
        resid_slow: np.ndarray,
        feats: dict,
        cube: CutoutCube,
        clean: CleanedDifferenceCube | None,
        loops_used: int,
    ) -> list[CandidateEvent]:
        L, cs, _ = z_fast.shape
        times, valid = feats["times"], feats["mask"]
        ok = valid > 0.5
        if np.sum(ok) < 16:
            return []
        psf_sigma = feats["psf_sigma"]
        x0, y0 = feats["core_origin_xy"]
        tx, ty = feats["target_xy"]

        psf_ker = make_tess_epsf((5, 5), 2.0, 2.0, sigma=psf_sigma, oversample=2)
        psf_ker = psf_ker / np.sqrt(float(np.sum(psf_ker**2)) + 1e-9)
        z_spatial_fast = nd_convolve(z_fast, psf_ker[None, :, :], mode="constant", cval=0.0)
        z_spatial_slow = (
            nd_convolve(z_slow, psf_ker[None, :, :], mode="constant", cval=0.0)
            if self.dual_track_slow
            else z_spatial_fast
        )

        track_configs = [
            (z_fast, resid_fast, z_spatial_fast, (("kn_fast", 0.8), ("kn_red", 2.5))),
            (z_slow, resid_slow, z_spatial_slow, (("sn_mid", 6.0), ("sn_slow", 12.0))),
        ]
        raw_cands: list[tuple[float, str, float, float, int, int, int, float, np.ndarray]] = []
        for z_src, resid_src, z_sp, scales in track_configs:
            for cy in range(1, cs - 1):
                for cx in range(1, cs - 1):
                    gx, gy = float(x0 + cx), float(y0 + cy)
                    if self.off_nuclear_only and np.hypot(gx - tx, gy - ty) < 1.1:
                        continue
                    z_pix_raw = z_sp[:, cy, cx]
                    med_p = float(np.median(z_pix_raw[ok]))
                    b_scale = _bartlett_red_noise_scale(z_pix_raw, ok, max_lag=3)
                    z_pix_ts = (z_pix_raw - med_p) / max(b_scale, 0.8)

                    peaks = _temporal_matched_filter_peaks(z_pix_ts, times, valid, scales_days=scales)
                    if not peaks:
                        continue
                    sc, track, tp_rel, dur_d, t_idx = peaks[0]
                    if sc < 2.5:
                        continue

                    w_lo, w_hi = max(0, t_idx - 1), min(L, t_idx + 2)
                    z_w = z_pix_ts[w_lo:w_hi]
                    ok_w = ok[w_lo:w_hi]
                    peak_frac = float(z_pix_ts[t_idx]) / max(float(np.sum(np.maximum(z_w[ok_w], 0.0))), 1e-4)
                    if dur_d <= 1.2 and peak_frac > 0.78:
                        sc *= 0.25

                    win = (np.abs(times - tp_rel) <= max(0.5 * dur_d, 0.6)) & ok
                    z_win = np.mean(z_src[win], axis=0) if np.any(win) else z_src[t_idx]
                    local_max_y, local_max_x = np.unravel_index(int(np.argmax(z_win)), z_win.shape)
                    drift_px = float(np.hypot(local_max_x - cx, local_max_y - cy))
                    if drift_px > 1.8:
                        sc *= 0.60

                    raw_cands.append((sc, track, tp_rel, dur_d, t_idx, cx, cy, drift_px, resid_src))

        raw_cands.sort(key=lambda r: -r[0])
        events: list[CandidateEvent] = []
        for sc, track, tp_rel, dur_d, t_idx, cx, cy, drift_px, resid_src in raw_cands:
            gx, gy = float(x0 + cx), float(y0 + cy)
            if any(
                abs((feats["t0_btjd"] + tp_rel) - ev.t_peak) < 2.0 and np.hypot(gx - ev.x_px, gy - ev.y_px) < 2.5
                for ev in events
            ):
                continue
            tp_btjd = feats["t0_btjd"] + tp_rel
            if self.use_30m_vetoes and clean is not None and sc >= 4.0:
                fl_m, ast_m = _check_30m_flare_and_3d_asteroid(clean, tp_btjd, dur_d, gx, gy)
                sc = float(sc * fl_m * ast_m)

            off_arcsec = float(np.hypot(gx - tx, gy - ty) * 21.0)
            pk_flux = max(float(resid_src[t_idx, cy, cx] * feats["core_scales"][cy, cx]) * 3.5, 1e-3)
            events.append(
                CandidateEvent(
                    cube_id=cube.cube_id,
                    score=float(sc),
                    t_peak=tp_btjd,
                    t_start=tp_btjd - 0.35 * dur_d,
                    duration_days=dur_d,
                    peak_flux_eps=pk_flux,
                    peak_mag=float(flux_eps_to_mag(pk_flux, zp=cube.zp_tess)),
                    track=f"3d_{track}",
                    x_px=gx,
                    y_px=gy,
                    offset_arcsec=round(off_arcsec, 1),
                    loops_used=loops_used,
                    diagnostics={"spatial_drift_px": round(drift_px, 2), "core_xy": (cx, cy)},
                )
            )
            if len(events) >= 4:
                break
        events.sort(key=lambda e: -e.score)
        return events

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        clean = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
        if clean is None:
            return []
        feats = extract_spatiotemporal_cube(cube, cfg=self.cube_cfg, sign=sign, clean=clean)
        if feats is None:
            return []
        clean_v = clean if self.use_30m_vetoes else None

        z_f, res_f, z_s, res_s = self._counterfactual_3d_z_map(
            feats["tokens"], feats["times"], feats["coords"], feats["is_outer"], feats["mask"], n_loops=self.fast_loops
        )
        events = self._extract_3d_candidates(z_f, res_f, z_s, res_s, feats, cube, clean_v, loops_used=self.fast_loops)
        if events and events[0].score >= self.refine_thresh and self.deep_loops > self.fast_loops:
            z_f, res_f, z_s, res_s = self._counterfactual_3d_z_map(
                feats["tokens"], feats["times"], feats["coords"], feats["is_outer"], feats["mask"], n_loops=self.deep_loops
            )
            events = self._extract_3d_candidates(z_f, res_f, z_s, res_s, feats, cube, clean_v, loops_used=self.deep_loops)
        return events


class AstroLoopUnifiedDetector:
    """Unified Nuclear + Off-Nuclear (0" - 74") Ensemble: AstroLoop1D (large, hybrid) + AstroLoopCube (base).

    Normalizes each model's score by its Dev-Bench 1% FAR scale so both nuclear and off-nuclear
    detections share a single calibrated trigger threshold!
    """

    name = "astro_loop_unified"
    version = "0.6.0"

    def __init__(
        self,
        det_1d: AstroLoop1DDetector,
        det_cube: AstroLoopCubeDetector,
        cube_scale: float = 0.65,
    ):
        self.det_1d = det_1d
        self.det_cube = det_cube
        self.cube_scale = cube_scale

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        evs_1d = self.det_1d.detect(cube, sign=sign)
        evs_cube = self.det_cube.detect(cube, sign=sign)

        combined: list[CandidateEvent] = list(evs_1d)
        for ev in evs_cube:
            ev_scaled = CandidateEvent(
                cube_id=ev.cube_id,
                score=float(ev.score * self.cube_scale),
                t_peak=ev.t_peak,
                t_start=ev.t_start,
                duration_days=ev.duration_days,
                peak_flux_eps=ev.peak_flux_eps,
                peak_mag=ev.peak_mag,
                track=ev.track,
                x_px=ev.x_px,
                y_px=ev.y_px,
                offset_arcsec=ev.offset_arcsec,
                loops_used=ev.loops_used,
                diagnostics=dict(ev.diagnostics, raw_cube_score=round(ev.score, 2)),
            )
            combined.append(ev_scaled)

        combined.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in combined:
            if all(abs(ev.t_peak - prev.t_peak) >= 2.0 or np.hypot(ev.x_px - prev.x_px, ev.y_px - prev.y_px) >= 2.0 for prev in final):
                final.append(ev)
                if len(final) >= 4:
                    break
        return final


class ClassicalGLRTDetector:
    """Pure non-neural classical baseline: CPM-deshifted linear comp-star ridge + matched-filter GLRT.

    Uses the exact same preprocessing, MAD normalization, asymmetric temporal matched filter,
    and 30m flare / 3D asteroid vetoes as AstroLoop1DDetector — with ZERO neural network —
    so Lockbox-Bench v2 comparisons measure the exact marginal gain of the Transformer world model.
    """

    name = "classical_cpm_glrt"
    version = "0.6.0"

    def __init__(self, ring_pen: float = 0.25, use_30m_vetoes: bool = True):
        self.ring_pen = float(ring_pen)
        self.use_30m_vetoes = bool(use_30m_vetoes)
        self.seq_cfg = SequenceFeatureConfig(n_channels=18)

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        clean = prepare_difference_cube(cube, sign=sign, apply_v5_cpm=True)
        if clean is None:
            return []
        feats = extract_full_sector_sequence(cube, cfg=self.seq_cfg, sign=sign, clean=clean)
        if feats is None:
            return []
        x, times, valid = feats["x"], feats["times"], feats["mask"]
        ok = valid > 0.5
        if np.sum(ok) < 24:
            return []

        # Per-cube linear comparison-star ridge regression (strictly sign-equivariant)
        X_reg = x[ok, 5:15].astype(np.float64)
        y = x[ok, 0].astype(np.float64)
        w = np.linalg.solve(X_reg.T @ X_reg + 2.0 * np.eye(10), X_reg.T @ y)
        r0 = (x[:, 0].astype(np.float64) - x[:, 5:15].astype(np.float64) @ w).astype(np.float32)

        med = float(np.median(r0[ok]))
        mad = float(np.median(np.abs(r0[ok] - med))) * 1.4826 + 1e-4
        z = np.clip((r0 - med - self.ring_pen * np.abs(x[:, 2])) / mad, -12.0, 12.0)

        peaks = _temporal_matched_filter_peaks(
            z, times, valid, scales_days=(("kn_fast", 0.8), ("kn_red", 2.5), ("sn_mid", 6.0), ("sn_slow", 12.0))
        )
        raw_events: list[CandidateEvent] = []
        for sc, track, tp_rel, dur_d, idx in peaks:
            tp_btjd = feats["t0_btjd"] + tp_rel
            fl_m, ast_m = 1.0, 1.0
            if self.use_30m_vetoes and sc >= 3.5:
                fl_m, ast_m = _check_30m_flare_and_3d_asteroid(
                    clean, tp_btjd, dur_d, float(cube.target_xy[0]), float(cube.target_xy[1])
                )
            sc_final = float(sc * fl_m * ast_m)
            pk_flux_eps = max(float(r0[idx]) * feats["ch0_scale_eps"], 1e-3)
            raw_events.append(
                CandidateEvent(
                    cube_id=cube.cube_id,
                    score=sc_final,
                    t_peak=tp_btjd,
                    t_start=tp_btjd - 0.35 * dur_d,
                    duration_days=dur_d,
                    peak_flux_eps=pk_flux_eps,
                    peak_mag=float(flux_eps_to_mag(pk_flux_eps, zp=cube.zp_tess)),
                    track=track,
                    x_px=float(cube.target_xy[0]),
                    y_px=float(cube.target_xy[1]),
                    offset_arcsec=0.0,
                    loops_used=0,
                    diagnostics={"raw_mf": round(sc, 2), "flare_mult": fl_m, "ast_mult": ast_m},
                )
            )

        raw_events.sort(key=lambda e: -e.score)
        final: list[CandidateEvent] = []
        for ev in raw_events:
            if all(abs(ev.t_peak - prev.t_peak) >= 2.0 for prev in final):
                final.append(ev)
                if len(final) >= 3:
                    break
        return final
