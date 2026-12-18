"""v11_spatiotemporal_vraenn: Spatiotemporal Whitened Dual-Orbit GLRT (v10) ensembled with
Villar et al. (arXiv:2010.11194 / arXiv:2103.12102) Spatial-Multivariate VRAENN + Isolation Forest.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import CandidateEvent, CutoutCube
from .v10_spatiotemporal_glrt import SpatiotemporalGlrtDetectorV10
from .vraenn_model import VRAENNAnomalyScorer, extract_spatial_multivariate_channels

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "benchmark" / "vraenn_dev_unsupervised.pt"


class SpatiotemporalVraennDetectorV11(SpatiotemporalGlrtDetectorV10):
    name = "v11_spatiotemporal_vraenn"
    version = "11.0"

    def __init__(self, vraenn_weight: float = 0.30, model_path: Path = DEFAULT_MODEL, **kwargs):
        super().__init__(**kwargs)
        self.vraenn_weight = vraenn_weight
        self.scorer = VRAENNAnomalyScorer.load(model_path) if model_path.exists() else None

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        evs = super().detect(cube, sign=sign)
        if not evs or self.scorer is None:
            return evs

        if max(e.score for e in evs) <= 2.2:
            return evs

        cleaned = self._clean_cube(cube)
        if cleaned is None:
            return evs
        t_g, resid, active, _, psf_sigma, _ = cleaned
        resid_s = float(sign) * resid
        tx, ty = float(cube.target_xy[0]), float(cube.target_xy[1])

        for ev in evs:
            if ev.score <= 2.2:
                continue
            X, ph, m = extract_spatial_multivariate_channels(
                t_g, resid_s, active, tx, ty, psf_sigma, t_center=ev.t_peak, half_window_days=8.0, n_grid=64
            )
            if np.sum(m) < 12:
                continue
            v_scores = self.scorer.score(X, ph, m)
            z_v = float(np.clip(v_scores["z_combined"], -4.0, 20.0))
            if z_v < -0.5:
                ev.score = float(ev.score * 0.80)
            else:
                ev.score = float(ev.score + self.vraenn_weight * max(z_v, 0.0))
            ev.diagnostics.update(
                {
                    "vraenn_z_rec": round(v_scores["z_recon"], 2),
                    "vraenn_z_if": round(v_scores["z_iforest"], 2),
                    "vraenn_z": round(z_v, 2),
                }
            )

        evs.sort(key=lambda e: -e.score)
        return evs
