---
name: tess-transient-hillclimb
description: Leakage-free hillclimbing harness and pre-registered archival search workflow for discovering faint kilonovae and missed supernovae in TESS Full-Frame Images (Skydex hunt: kilonovae-in-tess).
---

# TESS Transient Hillclimbing & Archival Search

Use this workflow to improve faint transient detection in TESS FFIs without overfitting real sky candidates, then run pre-registered galaxy waves with empirical null controls and 7-gate vetting.

## Directory & Data Layout

- Harness root: [`research/surveys/supernovae-kilonovae/tess-transients/`](../../research/surveys/supernovae-kilonovae/tess-transients/)
- Benchmark manifest (26 real Fausnaugh+2023 TESS SNe + 38 quiet GLADE+ galaxies): `research/surveys/supernovae-kilonovae/tess-transients/benchmark/raw_manifest.json`
- Immutable evaluator (`Dev-Bench` 60% / sealed `Lockbox-Bench` 40%): `research/surveys/supernovae-kilonovae/tess-transients/tesshunt/eval.py`
- Experiment leaderboard: `research/surveys/supernovae-kilonovae/tess-transients/experiments.tsv`
- Pluggable detectors: `research/surveys/supernovae-kilonovae/tess-transients/tesshunt/detectors/`

## Hillclimbing Loop (Dev-Bench Only!)

1. **Inspect failure diagnostics** from the previous run (`Top 5 Highest-Scoring False Alarms` and `Brightest Missed Positives`). Never inspect `Lockbox-Bench` failures.
2. **Form one clean physical hypothesis** (e.g., per-orbit baseline, gradient-jitter subtraction, Bartlett red-noise whitening, moving-vs-stationary 3D asteroid filter, SpatialVRAENN anomaly ensemble).
3. **Implement a new detector** subclassing or matching `Detector` (`detect(cube, sign=+1|-1) -> list[CandidateEvent]`). Every detector MUST treat `sign=-1` identically to `sign=+1` so inverted-flux null controls remain exact.
4. **Evaluate on Dev-Bench:**
   ```bash
   .venv/bin/python research/surveys/supernovae-kilonovae/tess-transients/scripts/run_eval.py <module>:<Class> --split dev --notes "<hypothesis>"
   ```
5. **Promote to sealed Lockbox-Bench** ONLY when a method meaningfully improves `H_score`, `m50_kn`/`m50_sn`, and real-SN recall while clearing hard gates (`ast_rej >= 95%`, `flare_rej >= 95%`, low `inv_far`):
   ```bash
   .venv/bin/python research/surveys/supernovae-kilonovae/tess-transients/scripts/run_eval.py <module>:<Class> --split lockbox --notes "Lockbox verification"
   ```

## Pre-Registered Blind Discovery & 7-Gate Vetting

1. Freeze the winning detector commit hash, Lockbox-calibrated threshold, and galaxy sample in `research/surveys/supernovae-kilonovae/tess-transients/PROTOCOL.md` before scanning real sky targets.
2. Run every galaxy-sector with matched **inverted-flux (`sign=-1`)** and **displaced-sky (`+4 px`)** null controls:
   ```bash
   .venv/bin/python research/surveys/supernovae-kilonovae/tess-transients/scripts/run_wave1.py --detector <module>:<Class> --threshold <TH> --limit 200
   ```
3. Inspect Before/During/After cutouts (`runs/wave1/cutouts/`) and audit `runs/wave1/wave1_vetting.json`. Never count an API lookup error as zero matches.
4. Check `https://skydex.org/submit.txt` and set `hunt: kilonovae-in-tess` before opening any Skydex PR (always confirm with the user first).
