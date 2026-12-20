# TESS Archival Transient Hillclimbing (`kilonovae-in-tess`)

Pre-registered archival search and leakage-free method hillclimbing harness targeting faint kilonovae and missed/uncataloged supernovae in TESS Full-Frame Images (FFIs) for the Skydex hunt `kilonovae-in-tess` (requested by Ashley Villar), integrating Villar et al. ([arXiv:2010.11194](https://arxiv.org/abs/2010.11194), [arXiv:2103.12102](https://arxiv.org/abs/2103.12102), [arXiv:1710.11576](https://arxiv.org/abs/1710.11576)).

## Key Results Summary

### 1. Leakage-Free Benchmark Progression (`v0` → `v18`)

All detector engineering was performed strictly on an immutable object-ID-stratified **`Dev-Bench`** (`328` trials on real TESS FFI cutouts with Villar+2017 kilonova, SN/FBOT/SBO, moving-asteroid, and M-dwarf flare injections) and verified once on a sealed **`Lockbox-Bench`** (`192` unseen trials). Full log: [`experiments.tsv`](experiments.tsv).

| Detector | Split | `@th2%` | `@th1%` | KN `m50` | SN `m50` | Real SNe | Flare Rej | Ast Rej | Inv FAR | `Pos/Inv` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_baseline` | Lockbox | 634.72 | — | 0.00 | 0.00 | `0 / 10` | — | — | — | — |
| `v16_clean_dual_glrt` | Lockbox | 4.95 | 5.88 | **17.29** | **17.01** | `1 / 10` (10%) | `100%` | `100%` | `0.00%` | `370.4×` |
| `v17_villar_vraenn_glrt` | Lockbox | 4.95 | 5.88 | **17.29** | **17.01** | **`2 / 10` (20%)** | `100%` | `100%` | `0.00%` | **`463.0×`** |
| `v18_compstar_vraenn_glrt` | Dev | **5.75** | **5.95** | **17.55** | **17.34** | `9 / 16` (56%) | `100%` | `95.8%` | `0.00%` | **`597.8×`** |

**Core algorithmic breakthroughs:**
- **Variable-star-free quiet CPM cleaner (`v12`):** Removes off-target variable stars before spatial regression, cutting median frame noise `1.89×` and orbit drift up to `14×`.
- **Shift-invariant `[P(x, y), ∂x I₀, ∂y I₀]` IVW 7×7 ePSF extractor (`v13`):** Analytically cancels sub-pixel pointing-drift dipoles `4–23×` at `~1.01×` white-noise cost.
- **Villar Unsupervised 5-Channel `SpatialVRAENN + IsolationForest` (`v17`):** Trained strictly unsupervised on `v16`-cleaned Dev-Bench negatives ([`vraenn_model.py`](tesshunt/detectors/vraenn_model.py)), doubling blind real-SN recall on the sealed Lockbox at zero false-alarm penalty.
- **Automated comparison-star thermal-focus & neighbor-bleed vetoes (`v18`):** Reduced real-sky raw trigger rate by `3.7×` between Wave 1 (`5.0%`) and Waves 2–3 (`1.3–1.5%`).

### 2. Complete Pre-ATLAS-South Southern Sky Survey (Waves 1–3)

Swept **`4,226 / 4,226` (100.0%)** pre-ATLAS-South southern massive galaxy-sectors across **`1,103` unique GLADE+ galaxies** (`δ < -30°`, `10.1–99.9 Mpc`, median `65.6 Mpc`, TESS Sectors `1–13` & `27–39`, **`~317.0` galaxy-years**):

| Wave | Protocol & Report | Detector | Scanned | Target (`+1`) | Inv Null (`-1`) | Disp Twin (`+4 px`) | Notable Real-Sky Recoveries |
|---|---|---|---:|---:|---:|---:|---|
| Wave 1 (`0–199`) | [`PROTOCOL.md`](PROTOCOL.md) · [`WAVE1_REPORT.md`](WAVE1_REPORT.md) | `v17` (`≥5.88`) | `200 / 200` | 10 | 5 | 4 | All 10 vetted & rejected (VSX YSO, Sector 8/35 thermal focus ramps) |
| Wave 2 (`200–499`) | [`PROTOCOL_WAVE2.md`](PROTOCOL_WAVE2.md) · [`WAVE2_REPORT.md`](WAVE2_REPORT.md) | `v18` (`≥5.95`) | `300 / 300` | 4 | 4 | 2 | **Blind SN rediscovery: `SN 2020xyw` (`DLT20q`)** in `IC 2200A` (`score = 25.97`) |
| Wave 3 (`500–4225`) | [`WAVE3_REPORT.md`](WAVE3_REPORT.md) | `v18` (`≥5.95`) | `3,726 / 3,726` | 56 | 63 | 51 | **Blind SN rediscovery: `SN 2018fpm` (`ASASSN-18to`)** in `NGC 7267` (`score = 11.73`, 9 d pre-discovery); UGSU CV `SSS_J134850.1-310835` (`VRAENN z = 12.0`); Changing-Look AGN `ESO 362-G18` (`score = 27.77`) |
| **Total** | — | — | **`4,226 / 4,226`** | **70** | **72** | **57** | **100% (`2/2`) blind recall on in-aperture Fausnaugh+2023 SNe; `0` uncataloged KNe/SNe** |

## Repository Structure

- [`tesshunt/`](tesshunt/) — Core Python package:
  - [`data.py`](tesshunt/data.py) — TESSCut FFI cutout fetcher & compressed `.npz` cache
  - [`models.py`](tesshunt/models.py) — Villar+2017 (`arXiv:1710.11576`) 3-component kilonova model, SN/FBOT/SBO light-curve models, M-dwarf flares, local TESS ePSF estimator, and stationary/moving PSF injectors
  - [`eval.py`](tesshunt/eval.py) — Immutable Dev/Lockbox benchmark generator & evaluator
  - [`catalogs.py`](tesshunt/catalogs.py) — GLADE+ galaxy selector, offline `tess-point` sector mapper, and multi-catalog vetting queries (VizieR Asiago SN, Fausnaugh+2023, VSX, Gaia DR3, JPL `sb_ident`, ALeRCE, OpenAlex)
  - [`vetting.py`](tesshunt/vetting.py) — Before/During/After (BDA) difference-image cutout & light-curve renderer
  - [`detectors/`](tesshunt/detectors/) — Pluggable detector ladder (`v0` → `v18`) + [`vraenn_model.py`](tesshunt/detectors/vraenn_model.py)
- [`scripts/`](scripts/) — Benchmark builder (`build_benchmark_cache.py`), evaluator (`run_eval.py`), VRAENN trainer (`train_vraenn.py`), and pipelined archival scanners (`run_wave1.py`, `run_wave2.py`, `run_wave3.py`)
- [`../../tests/test_tesshunt.py`](../../../../tests/test_tesshunt.py) — Unit & synthetic KN/asteroid injection tests (`6 / 6` passing)
- [`../tess-wave4-offnuclear/`](../tess-wave4-offnuclear/) — Wave 4 off-nuclear (`r ≤ 3.5 px`) post-Sector-39 (Cycles 5–8) expansion (`v19.2`, [`WAVE4_REPORT.md`](../tess-wave4-offnuclear/WAVE4_REPORT.md))

## Reproduction

```bash
# Run all 6 unit tests (nuclear + off-nuclear)
PYTHONPATH=research/supernovae-kilonovae/tess-transients .venv/bin/python -c "import tests.test_tesshunt as m; [getattr(m, n)() for n in dir(m) if n.startswith('test_')]"

# Evaluate v18 or v19 on Dev-Bench
PYTHONPATH=research/supernovae-kilonovae/tess-transients .venv/bin/python research/supernovae-kilonovae/tess-transients/scripts/run_eval.py v18_compstar_vraenn_glrt:CompStarVraennGlrtDetectorV18 --split dev

# Evaluate promoted v17 on sealed Lockbox-Bench
PYTHONPATH=research/supernovae-kilonovae/tess-transients .venv/bin/python research/supernovae-kilonovae/tess-transients/scripts/run_eval.py v17_villar_vraenn_glrt:VillarVraennGlrtDetectorV17 --split lockbox

# Resume Wave 4 off-nuclear post-S39 scanner
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python research/supernovae-kilonovae/tess-wave4-offnuclear/run_wave4.py --max-dl 60 --offset 200 --limit 60 --threshold 7.80
```
