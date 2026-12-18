# TESS Archival Transient Hillclimbing (`kilonovae-in-tess`)

Pre-registered archival search and leakage-free method hillclimbing harness targeting faint kilonovae and missed supernovae in TESS Full-Frame Images (FFIs) for Skydex hunt `kilonovae-in-tess` (requested by Ashley Villar).

## Structure

- [`tesshunt/`](tesshunt/) — Core Python package:
  - `data.py` — TESSCut FFI cutout fetcher & compressed `.npz` cache
  - `models.py` — Villar+2017 (`arXiv:1710.11576`) 3-component kilonova model, SN/FBOT/SBO light-curve models, M-dwarf flares, local TESS ePSF estimator, and stationary/moving PSF injectors
  - `eval.py` — Immutable Dev/Lockbox benchmark generator & evaluator
  - `catalogs.py` — GLADE+ galaxy selector, offline `tess-point` sector mapper, and auditable multi-catalog vetting queries
  - `detectors/` — Pluggable detector implementations evaluated on identical cubes
- [`scripts/build_benchmark_cache.py`](scripts/build_benchmark_cache.py) — Caches real TESS supernovae (Fausnaugh+2023 `J/ApJ/956/108`) and quiet GLADE+ galaxy cutouts
- [`scripts/run_eval.py`](scripts/run_eval.py) — Evaluates any detector on `dev` or `lockbox` and appends to [`experiments.tsv`](experiments.tsv)

## Usage

```bash
# Evaluate a detector on Dev-Bench
.venv/bin/python research/tess-transients/scripts/run_eval.py v0_baseline:BaselineV0Detector --split dev

# Evaluate promoted winner on sealed Lockbox-Bench
.venv/bin/python research/tess-transients/scripts/run_eval.py <module>:<Class> --split lockbox
```
