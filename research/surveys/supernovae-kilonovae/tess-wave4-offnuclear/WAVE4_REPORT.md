# Wave 4A Off-Nuclear Post-Sector-39 Southern TESS Search Report

- **Directory:** `research/supernovae-kilonovae/tess-wave4-offnuclear/`
- **Protocol:** [`PROTOCOL_WAVE4.md`](PROTOCOL_WAVE4.md)
- **Frozen Detector:** [`v19_offnuclear_glrt:OffNuclearVraennGlrtDetectorV19`](../tess-transients/tesshunt/detectors/v19_offnuclear_glrt.py) (`v19.2`)
- **Spatial Search Footprint:** Concentric 25-point stencil covering **nuclear (`r ≤ 0.5 px`) + off-nuclear (`1.2 ≤ r ≤ 3.5 px ≈ 25"–73.5"`)** offsets with `excl_radius = 4.6 px`, center-pixel bright foreground-star cap (`350 e⁻/s`), exact saved TESSCut `PC`/`CDELT` WCS astrometry ([`pixel_to_sky`](../tess-transients/tesshunt/data.py)), candidate-centered local deshifting, automated comparison-star focus & 3D moving-asteroid vetoes, and Villar's 5-channel `SpatialVRAENN + IsolationForest` centered on each candidate's off-nuclear position.
- **Operating Threshold:** `score >= 7.80` (Dev-Bench 2% FAR quantile `@th2% = 7.79`; Tier 1 `>= 9.15` = 1% FAR).
- **Wave 4A Scope Completed:** Top **`200 / 200`** nearby (`dL ≤ 60 Mpc`, ranked by `M_* / dL^2`) post-Sector-39 southern massive galaxy-sectors across **Cycle 5 (`S61–69`), Cycle 7 (`S87–97`), and Cycle 8 (`S98–106`)** (`200`-second FFI cadence binned 9:1 to `30`-minute cadence, **`~15.0` galaxy-years**), out of `5,253` total queued post-S39 southern galaxy-sectors (`2,407` with `dL ≤ 60 Mpc`) in `runs/wave4_targets.csv`.

---

## 1. Off-Nuclear Detector Validation (`v19.2`)

- **Real-Sky Off-Nuclear Supernova Proof:** On `ESO 194-021` (Sector 29, `52.5 Mpc`), `v19.2` **blindly recovered `SN 2020tld` (`ASASSN-20ls`, `sep = 55.0" = 2.62 px`)** — previously missed by nuclear-only `v18` (`score = 1.70`) — at **`score = 12.52`** (`inv = 0.59`, `21.2×` Pos/Inv contrast, `VRAENN z = 12.0, mono = True`, WCS position accurate to `2"`).
- **Dev-Bench Calibration (`328` trials, [`experiments.tsv`](../tess-transients/experiments.tsv)):** `@th2% = 7.79`, `@th1% = 9.15`, `KN m50 = 17.18 mag`, `AstRej = 95.83%`, `FlareRej = 100.00%`, `Real SNe = 43.75% (7/16)`.
- **Unit Tests:** `6 / 6` passing in [`tests/test_tesshunt.py`](../../../../tests/test_tesshunt.py), including synthetic off-nuclear GW170817 kilonova recovery at `r = 2.69 px (~56")` and moving-asteroid rejection.

---

## 2. Wave 4A Scan & Empirical Null-Control Summary (`200 / 200` ok)

All `200 / 200` cubes (`status = ok`, `0` fetch errors across Sectors `62–69`, `87–106`) scanned cleanly via [`run_wave4.py`](run_wave4.py):

| Score Threshold | Target Galaxies (`+1`) | Inverted-Flux Nulls (`-1`) | Displaced-Sky Twins (`+4 px`) |
|---|---:|---:|---:|
| `>= 7.80` (Frozen 2% FAR) | **8** (`4.0%`, 5 unique hosts) | 11 (`5.5%`) | **0** (`0.0%`) |
| `>= 9.30` (Tier 1) | **5** | 9 | 0 |
| `>= 10.00` | **3** | 7 | 0 |
| `>= 12.00` | **3** | 3 | 0 |

---

## 3. Complete 7-Gate Disposition of All 8 Wave 4A Survivors (`score >= 7.80`)

Catalog vetting logs (`runs/wave4_vetting.json`) and off-nuclear-centered Before/During/After cutouts (`runs/cutouts/*_bda.png`) were generated and visually inspected for all 8 survivors:

| # | Cube ID | Host (`dL`, `sep`) | Score (`inv`, `disp`) | Track (`T_pk`, `M_pk`, UTC) | VRAENN `z` (`mono`) | Final Disposition & Verification Gate |
|---:|---|---|---:|---|---:|---|
| 1 | `W4_G1261250_S063` | *(unlisted)* (`35.9 Mpc`, `10.2"`) | **16.29** (`43.06`, `3.16`) | `sn_slow` (`16.96`, `-15.82`, `2023-03-17`) | — | **REJECTED (Gates 1, 4):** Known VSX rotator `Gaia DR3 5385807148586263936` (`inv = 43.06 > pos`); recurrent across Waves 1 & 4 (S063, S090, S100). |
| 2 | `W4_G1261128_S063` | `NGC3717` (`16.3 Mpc`, `40.5"`) | **15.62** (`11.00`, `6.83`) | `sn_slow` (`17.67`, `-13.39`, `2023-03-21`) | `-0.46` (`False`) | **REJECTED (Gate 1):** Sector 63 linear pointing drift + extended bright-galaxy dipole mirrored across field stars (`inv = 11.00`, `vraenn_mono = False`). |
| 3 | `W4_G1261250_S100` | *(unlisted)* (`35.9 Mpc`, `0.0"`) | **13.24** (`32.92`, `0.42`) | `kn_fast` (`17.11`, `-15.66`, `2026-02-08`) | — | **REJECTED (Gates 1, 4):** Same recurrent variable `G1261250` (`inv = 32.92 > pos`, 4+ sectors). |
| 4 | `W4_G1150944_S106` | `NGC1381` (`31.5 Mpc`, `38.7"`) | **9.81** (`0.64`, `2.49`) | `sn_slow` (`17.58`, `-14.91`, `2026-07-25`) | `-0.28` (`False`) | **REJECTED (Gate 1):** Monotonic Sector 106 pointing-drift dipole flipping sign Before→After on both `NGC 1381` and star `(15, 14)` (`vraenn_mono = False`). |
| 5 | `W4_G1261264_S105` | `NGC1339` (`28.5 Mpc`, `41.2"`) | **9.71** (`1.69`, `0.10`) | `sn_slow` (`16.56`, `-15.71`, `2026-07-11`) | `0.04` (`False`) | **REJECTED (Gate 1):** Sawtooth per-orbit thermal focus ramp (`-20→+30` in Orbit 1 & Orbit 2) producing a cloverleaf focus quadrupole on bright elliptical `NGC 1339` (`vraenn_mono = False`). |
| 6 | `W4_G1150960_S064` | `NGC5121` (`18.6 Mpc`, `38.6"`) | **8.38** (`9.86`, `0.97`) | `sn_slow` (`18.01`, `-13.35`, `2023-04-19`) | `-0.75` (`False`) | **REJECTED (Gate 1):** Sector 64 monotonic pointing drift (`-35→+25 e-/s`, `inv = 9.86 > pos`) with dipoles across field stars (`vraenn_mono = False`). |
| 7 | `W4_G1261250_S090` | *(unlisted)* (`35.9 Mpc`, `0.0"`) | **8.11** (`3.43`, `3.07`) | `kn_fast` (`16.84`, `-15.93`, `2025-03-15`) | — | **REJECTED (Gate 4):** Same recurrent variable `G1261250` (4+ sectors). |
| 8 | `W4_G1151003_S094` | `IC5013` (`33.1 Mpc`, `37.2"`) | **8.01** (`6.61`, `0.00`) | `sn_slow` (`15.32`, `-17.28`, `2025-06-30`) | `2.36` (`True`) | **REJECTED (Gate 1):** Sawtooth per-orbit thermal focus ramp (`+120→-25` in Orbit 1, `+45→-80` in Orbit 2) mirrored on comparison star `(11, 2)`. |

---

## 4. Takeaways & Next Steps for Scaling Wave 4

- **Uncataloged Discovery Yield (Wave 4A, `200` cubes / `~15.0` gal-yr):** **0 uncataloged kilonovae or supernovae** survived all 7 gates.
- **Key Modeling Insight for `v19.3` (and MacroGrants Discussion):** All 5 non-variable Gate-1 false alarms on 200-second Cycle 5–8 off-nuclear cubes fell into just **two clean failure modes** around very bright (`K < 9.5`) nearby ellipticals/spirals:
  1. **Sawtooth per-orbit thermal focus ramps** repeating identically across Orbit 1 and Orbit 2 (`IC 5013` S094, `NGC 1339` S105) -> directly removable with an automated **Orbit-1 vs Orbit-2 sawtooth correlation veto**.
  2. **Monotonic pointing-drift dipoles/quadrupoles** on extended bright galaxies (`NGC 3717`, `NGC 1381`, `NGC 5121`) -> **already flagged `vraenn_mono = False` by Villar's `SpatialVRAENN` on 100% (`3/3`) of cases!**
- **Remaining Post-Sector-39 Queue:** `2,207` additional nearby (`dL ≤ 60 Mpc`) and `5,053` total (`dL ≤ 100 Mpc`) post-Sector-39 southern galaxy-sectors (`~379` additional galaxy-years across Cycles 5–8) are queued in `runs/wave4_targets.csv` and resume directly via:
  ```bash
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python research/supernovae-kilonovae/tess-wave4-offnuclear/run_wave4.py \
    --max-dl 60 --offset 200 --limit 60 --threshold 7.80 --dl-workers 12 --cpu-workers 4 --chunk-size 15
  ```
