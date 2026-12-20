"""v17_villar_vraenn_glrt: Dual-Orbit Shift-Invariant Quiet-CPM GLRT (v16) ensembled with
Ashley Villar's (arXiv:2010.11194 / arXiv:2103.12102) Spatial-Multivariate VRAENN + Isolation Forest!

Trained strictly unsupervised on the ultra-clean v16 shift-invariant deshifted residual cubes
of Dev-Bench negative/nuisance trials (zero transient labels, zero Lockbox leakage).
Evaluates every candidate's 5-channel spatial-diagnostic phase window (monopole, 1-px annulus,
2-3 px outer ring, x-dipole, y-dipole) in Villar's phase-conditioned bidirectional GRU VAE +
Isolation Forest latent space, boosting genuine spatiotemporal anomalies and suppressing
noise/nuisance lookalikes.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import CandidateEvent, CutoutCube
from .v16_clean_dual_glrt import CleanDualGlrtDetectorV16
from .vraenn_model import VRAENNAnomalyScorer, extract_spatial_multivariate_channels

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = ROOT / "benchmark" / "vraenn_v16_dev_unsupervised.pt"


class VillarVraennGlrtDetectorV17(CleanDualGlrtDetectorV16):
    name = "v17_villar_vraenn_glrt"
    version = "17.0"

    def __init__(self, vraenn_weight: float = 0.22, model_path: Path = DEFAULT_MODEL, **kwargs):
        super().__init__(**kwargs)
        self.vraenn_weight = vraenn_weight
        self.scorer = VRAENNAnomalyScorer.load(model_path) if model_path.exists() else None

    def detect(self, cube: CutoutCube, sign: int = 1) -> list[CandidateEvent]:
        evs = super().detect(cube, sign=sign)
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
            # Monopole dominance inside the 5-channel window (Channel 0 positive vs outer ring Channel 2)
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
