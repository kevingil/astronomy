# Wave 2 Archival TESS Search Report (`kilonovae-in-tess`)

- **Hunt:** Skydex `kilonovae-in-tess` (*"Kilonovae hiding in TESS"*, requested by Ashley Villar)
- **Frozen Detector:** `v18_compstar_vraenn_glrt:CompStarVraennGlrtDetectorV18` (`v18.0`, per [`PROTOCOL_WAVE2.md`](PROTOCOL_WAVE2.md))
- **Operating Threshold:** `score >= 5.95` (Dev-Bench 1% FAR quantile `thresh_far01`; above sealed Lockbox `5.88`)
- **Scan Scope:** Rows `200–499` (**300 new pre-ATLAS-South southern massive galaxy-sectors**, disjoint from Wave 1 rows `0–199`; `δ < -30°`, `10 ≤ dL ≤ 100 Mpc`, `|b| > 15°`, `7.5 ≤ K ≤ 13.5`, TESS Sectors `1–47`, ranked by `M_* / dL^2`; **combined Wave 1 + Wave 2 = 500 galaxy-sectors / ~37.5 galaxy-years**)

---

## 1. Wave 2 Scan & Empirical Null-Control Summary

All `300 / 300` galaxy-sectors fetched, scanned, and verified cleanly (`runs/wave2/wave2_results.csv`):

| Score Threshold | Target Galaxies (`+1`) | Inverted-Flux Nulls (`-1`) | Displaced-Sky Twins (`+4 px`) |
|---|---:|---:|---:|
| `>= 5.95` (Frozen 1% FAR) | **4** | 4 | 2 |
| `>= 6.50` (Tier 1) | **2** | 4 | 1 |
| `>= 8.00` | **2** | 3 | 1 |
| `>= 10.00` | **2** | 2 | 1 |

Compared to Wave 1 (`10 / 200 = 5.0%` raw survivor rate), `v18_compstar_vraenn_glrt`'s comparison-star thermal-focus veto and 9×9 neighbor-bleed veto cut the raw survivor rate by **3.7×** to **`4 / 300 = 1.3%`** while recovering a real southern supernova blind at `score = 25.97`!

---

## 2. Complete 7-Gate Disposition of All 4 Wave 2 Survivors (`score >= 5.95`)

Full catalog query logs: `runs/wave2/wave2_vetting.json`; Before/During/After cutouts: `runs/wave2/cutouts/*_bda.png`. All 4 survivors had `status = ok` on every queried archive including NASA JPL `sb_ident.api` (`0` small-body matches), VizieR Asiago SN, Fausnaugh+2023, VSX, Gaia DR3, and ALeRCE.

| Cube ID | Host (`dL`) | Score (`inv`, `disp`) | Track (`T_pk`, `M_pk`) | VRAENN `z` (`mono`) | Final Disposition & Verification Gate |
|---|---|---:|---|---:|---|
| **`W2_G1151531_S31`** | **IC 2200A (`54.1 Mpc`)** | **25.97** (`24.07`, `0.47`) | `sn_slow` (`15.41`, `-18.26`) | -0.60 (`False`) | **BLIND REAL SUPERNOVA REDISCOVERY (Gate 5 — Fausnaugh+2023):** Confirmed **`SN 2020xyw` (`DLT20q`)**, `TmagP = 14.63`, `tPeak = BTJD 2155.98`, `M = -19.02`. Textbook +220 e⁻/s rise & decay and razor-sharp monopole PSF in BDA cutout (`W2_G1151531_S31_bda.png`). Already cataloged (not submitted as new). |
| `W2_G1261192_S10` | ESO 320-031 (`34.7 Mpc`) | 15.54 (`16.31`, `0.31`) | `sn_slow` (`13.15`, `-19.56`) | -0.45 (`False`) | **REJECTED (Gates 1, 4):** Exact match to bright known VSX variable **`ASAS J115410-3952.0`** (`V = 8.42`, swinging `-8,000 → +3,500 e⁻/s`; `inv = 16.31 > pos`). |
| `W2_G1151531_S12` | IC 2200A (`54.1 Mpc`) | 6.33 (`3.04`, `0.17`) | `kn_fast` (`18.31`, `-15.35`) | 1.09 (`True`) | **REJECTED (Gate 1):** Gradual Sector 12 downward drift (`+12 → -10 e⁻/s`) with no localized burst at `BTJD 1629.34` and dipoles on neighbor stars `(15, 8)` & `(11, 2)`. |
| `W2_G1150984_S27` | NGC 7192 (`45.5 Mpc`) | 6.28 (`3.94`, `0.39`) | `sn_slow` (`17.29`, `-16.00`) | -0.21 (`False`) | **REJECTED (Gate 1):** Vertical pointing-shift dipole mirrored identically on star `(1, 3)` + `BTJD 2055` momentum-dump step (`stat_LLR = -8.3`, `vraenn_mono = False`). |

---

## 3. Combined Wave 1 + Wave 2 Conclusions (`500` Galaxy-Sectors, ~37.5 Galaxy-Years)

- **Real-Sky End-to-End Validation:** Blindly rediscovered **`SN 2020xyw` (`DLT20q`)** in `IC 2200A` (`54.1 Mpc`, Sector 31) at **`score = 25.97`** inside a 300 galaxy-sector blind sweep with only 4 total automated triggers.
- **Uncataloged Discovery Yield (Wave 1 + Wave 2):** **0 uncataloged kilonovae or supernovae** survived all 7 gates across the top `500` pre-ATLAS-South southern massive galaxy-sectors (`rows 0–499`). No Skydex PR is opened until a novel uncataloged transient survives all 7 gates.
- **Next Expansion (Wave 3):** `1,093` additional pre-ATLAS-South southern massive galaxy-sectors (`rows 500–1592` in `runs/wave1/wave1_targets.csv`, ~82 additional galaxy-years) remain queued and ready to run directly via `scripts/run_wave2.py --offset 500 --limit 500`.
