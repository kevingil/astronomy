# Wave 4 Pre-Registered Archival Search Protocol: Off-Nuclear Post-Sector-39 Southern TESS Sweep

- **Date Frozen:** 2026-12-18 (prior to scanning any Wave 4 target cubes)
- **Branch:** `research/tess-wave4-offnuclear`
- **Frozen Detector:** `v19_offnuclear_glrt:OffNuclearVraennGlrtDetectorV19` (`v19.2`)
- **Spatial Search Footprint:** Concentric 25-point stencil covering both **nuclear (`r ≤ 0.5 px`)** and **off-nuclear (`1.2 ≤ r ≤ 3.5 px`, `~25"–73.5"`, `3.6–21 kpc` at `30–60 Mpc`)** offsets, with `excl_radius = 4.6 px`, center-pixel bright foreground-star cap (`350 e⁻/s`), candidate-centered local deshifting, automated comparison-star focus veto, 3D moving-asteroid track veto, and Villar 5-channel `SpatialVRAENN + IsolationForest` centered at the candidate's off-nuclear position.
- **Dev-Bench Calibration (`v19.2`, 328 trials):**
  - `@th2% = 7.79` (2% FAR quantile), `@th1% = 9.15` (1% FAR quantile)
  - `KN m50 = 17.18 mag`, `AstRej = 95.83%`, `FlareRej = 100.00%`, `Real SNe = 43.75% (7/16)`
  - **Live Off-Nuclear Benchmark Proof:** Blindly recovered `SN 2020tld` (`ASASSN-20ls`, `sep = 55.0" = 2.62 px` in `ESO 194-021` S29, missed by nuclear-only `v18` at `1.70`) at **`score = 12.52`** (`inv = 0.59`, `21.2×` Pos/Inv, `VRAENN z = 12.0, mono = True`, WCS position accurate to `2"`).
- **Frozen Operating Threshold:**
  - **Primary Vetting Threshold:** `score >= 7.80` (Dev-Bench 2% FAR quantile; Tier 1 high-confidence `>= 9.15` = 1% FAR quantile).
- **Target Sample (`runs/wave4/wave4_targets.csv`):**
  - All post-Sector-39 southern massive galaxy-sectors covering the `1,100` GLADE+ southern hosts (`δ < -30°`, `10–100 Mpc`, `|b| > 15°`, `7.5 ≤ K ≤ 13.5`) across **Cycle 5 (`S61–69`), Cycle 7 (`S87–97`), and Cycle 8 (`S98–106`)** — `5,253` total galaxy-sectors (`~394.1` galaxy-years, 200s cadence binned to 30m).
  - **Priority Tier 4A:** Nearby `dL ≤ 60 Mpc` subset (`2,407` galaxy-sectors across `558` galaxies, `~180.6` galaxy-years), ranked by `M_* / dL^2` (`priority_score`), where off-nuclear offsets (`25"–73"`) map directly to physical natal-kick and spiral-disk radii (`5–21 kpc`) and kilonovae peak above `17.5–18.0 mag`.
- **Matched Empirical Null Controls (Every Cube):**
  - `+1` Target Galaxy (`v19.2`), `-1` Inverted-Flux Null (`v19.2`), and `+4 px` Displaced-Sky Twin (`v19.2`).
- **7-Gate Vetting Protocol:** Every survivor (`score >= 7.80`) is queried at its **exact WCS candidate sky coordinate `(ra_cand, dec_cand)`** against VizieR (Asiago SN, Fausnaugh+2023, VSX, Gaia DR3), JPL `sb_ident`, ALeRCE, and TNS/literature, with off-nuclear-centered Before/During/After cutouts visually inspected and comparison-star forensics verified before promoting any candidate.
