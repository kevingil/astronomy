#!/usr/bin/env python3
"""Train Villar-inspired SpatialVRAENN + Isolation Forest strictly unsupervised on Dev-Bench nulls.

Zero transient labels and zero Lockbox cubes are ever seen during training.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tesshunt.detectors.v16_clean_dual_glrt import CleanDualGlrtDetectorV16
from tesshunt.detectors.vraenn_model import (
    VRAENNAnomalyScorer,
    extract_spatial_multivariate_channels,
)
from tesshunt.eval import build_benchmark_trials

MODEL_PATH = ROOT / "benchmark" / "vraenn_v16_dev_unsupervised.pt"


def main():
    t0 = time.time()
    print("Building Dev-Bench null/nuisance trials for unsupervised VRAENN training...")
    trials = build_benchmark_trials(split="dev")
    # STRICTLY unsupervised on negative/null/impostor Dev trials (zero positives, zero Lockbox!)
    neg_trials = [tr for tr in trials if not tr.is_positive]
    print(f"Extracting 5-channel spatial time series from {len(neg_trials)} Dev negative trials...")

    cleaner = CleanDualGlrtDetectorV16()
    rng = np.random.default_rng(2026)

    X_list, P_list, M_list = [], [], []
    for tr in neg_trials:
        cleaned = cleaner._clean_cube(tr.cube)
        if cleaned is None:
            continue
        t_g, resid, active, _, psf_sigma, _ = cleaned
        resid_s = float(tr.sign) * resid
        tx, ty = float(tr.cube.target_xy[0]), float(tr.cube.target_xy[1])
        t_act = t_g[active]
        if len(t_act) < 30:
            continue
        tmin, tmax = float(t_act[0]), float(t_act[-1])
        # Sample 3 windows per negative cube (including true peak window for asteroids/flares!)
        centers = [float(rng.uniform(tmin + 3.0, tmax - 3.0)) for _ in range(3)]
        if tr.true_tpeak is not None and tmin <= tr.true_tpeak <= tmax:
            centers[0] = float(tr.true_tpeak)
        for tc in centers:
            X, ph, m = extract_spatial_multivariate_channels(
                t_g, resid_s, active, tx, ty, psf_sigma, t_center=tc, half_window_days=8.0, n_grid=64
            )
            if np.sum(m) >= 16:
                X_list.append(X)
                P_list.append(ph)
                M_list.append(m)

    print(f"Training SpatialVRAENN + Isolation Forest on {len(X_list)} unsupervised windows...")
    scorer = VRAENNAnomalyScorer(latent_dim=8, hidden_dim=24, seed=42)
    scorer.fit(X_list, P_list, M_list, epochs=40)
    scorer.save(MODEL_PATH)
    print(f"Saved unsupervised VRAENN model -> {MODEL_PATH} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
