# Roman J134729.81+493529.5 — Ultracool T4V Methane Brown Dwarf (212 pc)

**SkyDex Submission:** Branch [`kevingil:finding/roman-p1023-j134729-493529`](https://github.com/dexes-org/skydex/compare/main...kevingil:skydex:finding/roman-p1023-j134729-493529) *(ready to open PR — `check_finding.py` exit `0`, 0 hard failures)*

![4K Solar-Render visualization of Roman J134729.81+493529.5 surrounded by real Roman WFI field galaxies](images/solar_render.png)

## Summary

`Roman J134729.81+493529.5` (`RA = 206.874206°`, `Dec = +49.591517°`, `l = 101.051°`, `b = +65.087°`, skycell `209p50x66y50`) is a newly discovered, bright (`F129 = 22.056 ± 0.009 AB`), optically blank ultracool **`T4V` methane brown dwarf** (`Teff ≈ 1,150 K`, photometric distance `d ≈ 212 pc`, Galactic height `Z ≈ +192 pc`) discovered across all eight NASA Roman WFI imaging filters in Program `1023` (`2026-11-09`) and independently confirmed `48.9 d` earlier in Program `1022` (`2026-09-21`).

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 206.874206°`, `Dec = +49.591517°` (`l = 101.051°`, `b = +65.087°`) |
| **Roman Programs / Skycell** | Programs `1023` (`2026-11-09`) & `1022` (`2026-09-21`, `48.9 d` baseline) · `209p50x66y50` |
| **Spectral Type / Teff / Distance** | `T4V` · `Teff ≈ 1,150 K` · `d ≈ 212 pc` (`Z ≈ +192 pc` above Galactic plane) |
| **8-Band Roman SED (P1023)** | `F062 > 27.4` (`3σ`), `F087 = 24.679`, `F106 = 22.447`, `F129 = 22.056`, `F146 = 22.373`, `F158 = 22.421`, `F184 = 23.215`, `F213 = 22.650 AB` |
| **Methane Trough & K-Recovery** | `F129 − F184 = −1.159 ± 0.027 mag` (`43σ` trough) · `F184 − F213 = +0.565 ± 0.036 mag` (`15.7σ`) |
| **Multi-Detector Verification** | `25` individual L2 detections across `4` WFI detectors (`wfi01`, `wfi05`, `wfi11`, `wfi14`) |
| **Raw Float32 Coadd Audit** | `20.7σ–325.5σ` across 7 P1023 + 2 P1022 bands · `0` NaN, `0` zero-W, `0/270–276` shifted-sky null |
| **Morphology & Astrometry** | `r50 = 0.1155"` (PSF locus `0.1155 ± 0.0048"`), `ell = 0.010` · `48.9 d` shift `(+8.2, +6.0) mas` |
| **Model Rejection (`0.08m` floor)** | `T4V` `χ² = 0.92 / 6 dof` · rejects Power-law (`ΔAICc = +509.6`), Blackbody (`+345.1`), `L5V` (`+285.7`), `M8V` (`+278.6`) |
| **Novelty Verification** | Blank in DESI DR9; `0` stacked PS1 DR2, `0` CatWISE2020, `0` SIMBAD, `0` TNS, `0` ZTF/ALeRCE, `0` SkyDex |

## Real Roman WFI & DESI Legacy DR9 Cutouts (14" × 14")

![DESI DR9 Blank](images/legacy_dr9_blank.webp)
![Roman F062 Optical Dropout](images/roman_f062_dropout.webp)
![Roman F129 J-Peak](images/roman_f129_jpeak.webp)
![Roman P1022 F146 Independent Epoch](images/roman_p1022_f146_confirm.webp)
![Roman F184 H2O+CH4 Trough](images/roman_f184_ch4_trough.webp)
![Roman F213 K-Band Recovery](images/roman_f213_krecovery.webp)

## Reproduce

```bash
python3 -I code/reproduce.py
```
