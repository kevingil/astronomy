# Roman J033034.82-523417.2 — Compact Red F213 Candidate (CRD-1)

**SkyDex Submission:** [Merged on SkyDex (PR #5381)](https://github.com/macrogrants/skydex/pull/5381) · [Live Entry](https://skydex.org/roman-five-compact-red-f213-candidates)

![Up-close dusty high-z galaxy / Little Red Dot visualization and NASA Roman WFI cutouts of Roman J033034.82-523417.2](images/solar_render.png)

## Summary

`Roman J033034.82-523417.2` is an unreported, optically blank, diffraction-limited `2.13 μm` compact red source (`F213 = 23.23 ± 0.022 AB`, `F158 − F213 = +1.77 mag`, `r50 = 0.155″`, `ell = 0.075`) discovered in NASA Roman WFI Program `1061` (`054m53x61y39`, observed `2026-10-27`).

Isolated in Abell 3128 / Program 1061 (`054m53x61y39`). Part of the 6,939-skycell Roman F213 compact-red search cohort reported in SkyDex PR #5381.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 52.645091°`, `Dec = -52.571449°` (`b = -51.1°`) |
| **Roman Program / Skycell** | Program `1061` · `054m53x61y39` (`2026-10-27`) |
| **F213 Brightness & Color** | `F213 = 23.225 ± 0.022 AB` · `F158 − F213 = +1.772` (`5` bands) |
| **Morphology** | `r50 = 0.155″`, `FWHM = 0.317″`, `ellipticity = 0.075` (point-like PSF) |
| **L4 Exposure Verification** | `42` L4 visits (`14` F213, `0/14` extended) on `wfi01,wfi02,wfi10,wfi11` (`2594.6x3016.3 px` dither) |
| **Raw ASDF Control** | `F213 z = 62.8σ` · `0` NaNs · `1/300` shifted-sky nulls |
| **Gaia WCS Lock** | `10` stars (`ΔRA = 16.5 mas`, `ΔDec = -1.2 mas`) |
| **SED Fit & Brown-Dwarf Rejection** | `v_lrd` (`z_phot ≈ 2.6`) · M8–T6 brown dwarfs rejected by `ΔAICc = +500.2` |
| **Archival Check** | DES-blank; 0 matches in 10 catalogs |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F062` | `26.19 AB` |
| `F106` | `25.856 AB` |
| `F146` | `25.073 AB` |
| `F158` | `24.997 AB` |
| `F213` | `23.225 AB` |

## Real Roman WFI Cutouts

![crd1_before_des_rgb.webp](images/crd1_before_des_rgb.webp)
![crd1_roman_f158.webp](images/crd1_roman_f158.webp)
![crd1_roman_f213.webp](images/crd1_roman_f213.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
