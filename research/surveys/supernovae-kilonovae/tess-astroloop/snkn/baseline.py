"""Classical comparison-star-regressed matched-filter baseline for apples-to-apples Benchmark v2 comparison.

Uses the exact same 16-channel full-sector representation as AstroLoop1D, fits a linear ridge
regression from the 10 comparison-star / focus / sky / pointing channels to channel 0 (target
monopole) — strictly sign-equivariant — and runs the exact same asymmetric transient matched filter.
"""

from __future__ import annotations

import numpy as np

from .config import SequenceFeatureConfig
from .data.cube import CandidateEvent, CutoutCube
from .data.features import extract_full_sector_sequence
from .detect import _temporal_matched_filter_peaks
from .physics import flux_eps_to_mag


class ClassicalCompStarBaseline:
    """Linear ridge comparison-star subtraction + asymmetric matched-filter baseline."""

    name = "classical_compstar_mf"
    version = "1.0"

    def __init__(self, seq_cfg: SequenceFeatureConfig | None = None, ridge: float = 2.0):
        self.seq_cfg = seq_cfg or SequenceFeatureConfig()
        self.ridge = ridge

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        feats = extract_full_sector_sequence(cube, cfg=self.seq_cfg, sign=sign)
        if feats is None:
            return []

        x, times, valid = feats["x"], feats["times"], feats["mask"]
        ok = valid > 0.5
        if np.sum(ok) < 20:
            return []

        # Regress target monopole ch0 against comparison stars + focus + sky + pointing (channels 5..14)
        # Strictly sign-equivariant because both X_reg and y negate under sign=-1!
        X_reg = x[ok, 5:15].astype(np.float64)
        y = x[ok, 0].astype(np.float64)
        A = X_reg.T @ X_reg + self.ridge * np.eye(X_reg.shape[1])
        w = np.linalg.solve(A, X_reg.T @ y)

        pred = x[:, 5:15].astype(np.float64) @ w
        resid0 = x[:, 0].astype(np.float64) - pred
        # Also subtract outer-ring residual penalty
        r2 = np.abs(x[:, 2].astype(np.float64))
        mad = float(np.median(np.abs(resid0[ok] - np.median(resid0[ok])))) * 1.4826 + 1e-4
        z_clean = ((resid0 - 0.35 * r2) / mad).astype(np.float32)

        peaks = _temporal_matched_filter_peaks(z_clean, times, valid)
        events: list[CandidateEvent] = []
        seen_t: list[float] = []
        for sc, track, tp_rel, dur_d, idx in peaks:
            if any(abs(tp_rel - st) < 2.0 for st in seen_t):
                continue
            seen_t.append(tp_rel)
            pk_flux = max(float(resid0[idx]) * feats["ch0_scale_eps"], 1e-3)
            events.append(
                CandidateEvent(
                    cube_id=cube.cube_id,
                    score=float(sc),
                    t_peak=feats["t0_btjd"] + tp_rel,
                    t_start=feats["t0_btjd"] + tp_rel - 0.35 * dur_d,
                    duration_days=dur_d,
                    peak_flux_eps=pk_flux,
                    peak_mag=float(flux_eps_to_mag(pk_flux, zp=cube.zp_tess)),
                    track=track,
                    x_px=float(cube.target_xy[0]),
                    y_px=float(cube.target_xy[1]),
                    offset_arcsec=0.0,
                    loops_used=0,
                )
            )
            if len(events) >= 3:
                break
        return events
