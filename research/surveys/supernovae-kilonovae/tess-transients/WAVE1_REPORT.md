# Wave 1 Archival TESS Search Report (`kilonovae-in-tess`)

- **Hunt:** Skydex `kilonovae-in-tess` (*"Kilonovae hiding in TESS"*, requested by Ashley Villar)
- **Frozen Detector:** `v17_villar_vraenn_glrt:VillarVraennGlrtDetectorV17` (`v17.0`, per [`PROTOCOL.md`](PROTOCOL.md))
- **Operating Threshold:** `score >= 5.88` (sealed Lockbox 1% FAR quantile `thresh_far01`)
- **Scan Scope:** Top `200` pre-ATLAS-South southern massive galaxy-sectors (`δ < -30°`, `10 <= dL <= 100 Mpc`, `|b| > 15°`, `7.5 <= K <= 13.5`, TESS Sectors `1–47`, ranked by `M_* / dL^2`; `~15.0` galaxy-years of continuous 30-min cadence monitoring)

---

## 1. Hillclimbing Progression & Sealed Lockbox Verification

Full experiment log: [`experiments.tsv`](experiments.tsv).

| Split | Detector | `@th2%` | `@th1%` | KN `m50@2%` | SN `m50@2%` | Real SNe | AstRej | FlareRej | InvFAR | Pos/Inv |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dev (328 trials) | `v0_baseline` | 502.03 | 559.34 | 0.00 | 0.00 | 0.0% (0/16) | 100.0% | 100.0% | 0.00% | 0.0× |
| Dev (328 trials) | `v8_unbiased_glrt` | 11.94 | 17.91 | 0.00 | 17.23 | 43.8% (7/16) | 95.8% | 100.0% | 4.17% | 3.7× |
| Dev (328 trials) | `v10_spatiotemporal_glrt` | 8.59 | 11.60 | 0.00 | 17.23 | 50.0% (8/16) | 95.8% | 100.0% | 8.33% | 0.6× |
| Dev (328 trials) | `v14_optimal_mf_glrt` | 6.45 | 7.25 | 17.55 | 17.23 | 50.0% (8/16) | 95.8% | 95.8% | 0.00% | 706.5× |
| Dev (328 trials) | `v16_clean_dual_glrt` (`16.1`) | **6.16** | **7.25** | **17.55** | 0.00 | **62.5% (10/16)** | 91.7% | **100.0%** | **0.00%** | 706.5× |
| **Lockbox (192)** | `v0_baseline` | 634.72 | 672.87 | 0.00 | 0.00 | 0.0% (0/10) | 100.0% | 100.0% | 0.00% | 0.0× |
| **Lockbox (192)** | `v16_clean_dual_glrt` (`16.3`) | **4.95** | **5.88** | **17.29** | **17.01** | 10.0% (1/10) | 92.9% | **100.0%** | **0.00%** | 370.4× |
| **Lockbox (192)** | **`v17_villar_vraenn_glrt`** | **4.95** | **5.88** | **17.29** | **17.01** | **20.0% (2/10)** | 92.9% | **100.0%** | **0.00%** | **463.0×** |

**Key Methodological Discoveries from Dev-Bench Diagnostics:**
1. Global `J_all` multiplicative/gradient spatial regression copied off-target variable stars directly onto quiet galaxy cores; removing it and restricting CPM SVD modes to quiet non-variable off-target pixels cut median frame noise `1.89×` (`5.34 → 2.83 e⁻/s`) and drift up to `14×`.
2. Local shift-invariant `[P(x, y), ∂x I_0, ∂y I_0]` IVW 7×7 ePSF extraction cancelled sub-pixel pointing-drift dipoles (`4–23×` drift reduction at `~1.00–1.02×` white-noise cost) with zero off-target variable-star leakage.
3. Ashley Villar's unsupervised 5-channel `SpatialVRAENN + IsolationForest` (`arXiv:2010.11194`), trained strictly on Dev-Bench negatives, doubled blind real-SN recall (`10% → 20%`) and boosted `Pos/Inv` (`370.4× → 463.0×`) on the sealed Lockbox holdout at identical `@th2% = 4.95` / `@th1% = 5.88`.

---

## 2. Wave 1 Southern Sky Scan & Matched Null Controls

All `200 / 200` galaxy-sectors fetched and evaluated cleanly (`runs/wave1/wave1_results.csv`):

| Score Threshold | Target Galaxies (`+1`) | Inverted-Flux Nulls (`-1`) | Displaced-Sky Twins (`+4 px`) |
|---|---:|---:|---:|
| `>= 5.88` (Lockbox 1% FAR) | **10** | 5 | 4 |
| `>= 6.50` (Tier 1) | **7** | 4 | 2 |
| `>= 8.00` | **5** | 2 | 2 |
| `>= 10.00` | **4** | 1 | 2 |

---

## 3. Complete 7-Gate Disposition of All 10 Wave 1 Survivors (`score >= 5.88`)

Every survivor above `5.88` underwent automated multi-catalog queries (`runs/wave1/wave1_vetting.json`), multi-sector recurrence checks, visual Before/During/After 2D cutout inspection (`runs/wave1/cutouts/*_bda.png`), and off-target comparison-star forensics. (Note: NASA JPL `sb_ident.api` returned transient HTTP errors on several queries and is logged as `error`—never counted as zero matches; all 10 survivors were independently ruled out on stronger spatial/multi-sector/catalog grounds.)

| Cube ID | Host (`dL`) | Score (`inv`, `disp`) | Track (`T_pk`) | VRAENN `z` (`mono`) | Final Disposition & Rejection Gate |
|---|---|---:|---|---:|---|
| `W1_G1261250_S10` | GLADE 1261250 (`35.9 Mpc`) | 17.82 (`3.31`, `2.02`) | `kn_fast` (`17.25`) | 1.49 (`False`) | **REJECTED (Gates 1, 2, 4):** Bright off-galaxy variable star at `(x=5, y=9)` (3.5 px W of core); recurs in S10, S36 (`inv=7.91`), S37; VSX `ROT` nearby. |
| `W1_G1261250_S37` | GLADE 1261250 (`35.9 Mpc`) | 16.57 (`2.09`, `0.17`) | `sn_slow` (`15.23`) | 2.22 (`True`) | **REJECTED (Gates 1, 2, 4):** Same bright off-galaxy variable star at `(x=5, y=9)` in S37 BDA cutout. |
| `W1_G1261219_S08` | NGC 2305 (`50.0 Mpc`) | 14.17 (`0.81`, `0.00`) | `sn_slow` (`14.66`) | -0.07 (`False`) | **REJECTED (Gate 1):** Bright foreground `G=11.2` Gaia star dipole at `(7, 8)` + TESS Sector 8 `BTJD 1518`/`1535` safe-mode thermal recovery ramp. |
| `W1_G1151468_S13` | GLADE 1151468 (`74.7 Mpc`) | 11.01 (`0.48`, `0.18`) | `sn_slow` (`16.60`) | 2.83 (`True`) | **REJECTED (Gates 1, 2, 4):** Exact 0.1" match to VSX variable **`ASASSN-V J200846.89-610559.8`** (`YSO`, `V=13.2`); continuous irregular variability in S13 & S27. |
| `W1_G1150857_S12` | NGC 2434 (`25.4 Mpc`) | 9.76 (`6.35`, `2.46`) | `sn_slow` (`16.18`) | 2.68 (`True`) | **REJECTED (Gates 1, 2):** Bright elliptical core pointing-drift dipoles across 3 sectors (`S08`, `S12` with `inv=6.35`, `S13`). |
| `W1_G1151468_S27` | GLADE 1151468 (`74.7 Mpc`) | 7.20 (`10.20`, `0.19`) | `kn_fast` (`17.95`) | 0.32 (`False`) | **REJECTED (Gates 2, 4):** Same VSX variable `ASASSN-V J200846.89-610559.8` (`inv=10.20 > pos=7.20`). |
| `W1_G1150857_S08` | NGC 2434 (`25.4 Mpc`) | 6.53 (`3.13`, `0.00`) | `sn_slow` (`15.49`) | 1.42 (`False`) | **REJECTED (Gates 1, 2):** Sector 8 `BTJD 1518` thermal reset ramp + multi-sector recurrence on NGC 2434. |
| `W1_G1150857_S13` | NGC 2434 (`25.4 Mpc`) | 6.34 (`2.20`, `2.74`) | `sn_slow` (`16.57`) | 0.32 (`False`) | **REJECTED (Gates 1, 2):** Multi-sector core drift on NGC 2434 (`S08`, `S12`, `S13`). |
| `W1_G1151392_S35` | ESO 434-040 (`36.0 Mpc`) | 6.22 (`0.15`, `0.24`) | `kn_fast` (`18.89`) | 4.19 (`True`) | **REJECTED (Gate 1 + Comparison Star):** Sector 35 Cam2 CCD3 post-glint (`sky_max=15,692 e⁻/s`) thermal focus step across Orbit 1→2; bright comparison star `(13, 2)` mirrors the exact `+15 → +8 e⁻/s` Orbit-2 decay (`+7.9 → -0.3 e⁻/s`). |
| `W1_G1150912_S35` | NGC 3108 (`39.0 Mpc`) | 6.06 (`0.50`, `0.10`) | `sn_slow` (`15.52`) | 3.85 (`True`) | **REJECTED (Gate 1 + Comparison Star):** Same Sector 35 Cam2 CCD3 thermal focus ramp (`sky_max=16,098 e⁻/s`); comparison star `(8, 13)` tracks `tgt_dF` 1:1 (`-116 → +249 e⁻/s`). |

---

## 4. Conclusion & Next Expansion Opportunities

- **Wave 1 Result:** **0 genuine uncataloged kilonova or supernova candidates** survived all 7 vetting gates across the top `200` pre-ATLAS-South southern massive galaxy-sectors (`~15.0` galaxy-years at `10–100 Mpc`). No Skydex submission PR is warranted from Wave 1 alone.
- **Ready-to-Scale Upgrades for Wave 2 (the remaining `1,393` pre-ATLAS-South southern galaxy-sectors already mapped in `runs/wave1/wave1_targets.csv`):**
  1. Add an automated **co-moving comparison-star focus/thermal breathing veto** (rejecting Sector 8 / Sector 35-style camera-wide multiplicative focus ramps directly in the detector, which eliminated our last 2 visual false alarms).
  2. Fix Track B `best_outer_snr` threshold (`5.8` vs `4.8`) and add automated multi-sector recurrence scoring across all sectors of each galaxy in `wave1_targets.csv`.
  3. Scale `scripts/run_wave1.py --limit 1500` (~18 minutes with 4–8 workers) across all remaining pre-ATLAS-South southern massive galaxies (`~110+` galaxy-years) to hunt for genuine missed southern SNe and kilonovae.
