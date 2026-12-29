# Roman J214354.28-383948.7 — Compact Red F213 Candidate (CRD-3)

**SkyDex Submission:** [Merged on SkyDex (PR #5381)](https://github.com/macrogrants/skydex/pull/5381) · [Live Entry](https://skydex.org/roman-five-compact-red-f213-candidates)

![Up-close dusty high-z galaxy / Little Red Dot visualization and NASA Roman WFI cutouts of Roman J214354.28-383948.7](images/solar_render.png)

## Summary

`Roman J214354.28-383948.7` is an unreported, optically blank, diffraction-limited `2.13 μm` compact red source (`F213 = 22.74 ± 0.058 AB`, `F158 − F213 = +1.66 mag`, `r50 = 0.154″`, `ell = 0.049`) discovered in NASA Roman WFI Program `1020` (`325m38x44y41`, observed `2026-12-05`).

Isolated in Program 1020 (`325m38x44y41`). Part of the 6,939-skycell Roman F213 compact-red search cohort reported in SkyDex PR #5381.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 325.976146°`, `Dec = -38.663523°` (`b = -49.1°`) |
| **Roman Program / Skycell** | Program `1020` · `325m38x44y41` (`2026-12-05`) |
| **F213 Brightness & Color** | `F213 = 22.739 ± 0.058 AB` · `F158 − F213 = +1.658` (`6` bands) |
| **Morphology** | `r50 = 0.154″`, `FWHM = 0.328″`, `ellipticity = 0.049` (point-like PSF) |
| **L4 Exposure Verification** | `6` L4 visits (`2` F213, `0/2` extended) on `wfi12,wfi14` (`1399.6x2234.6 px` dither) |
| **Raw ASDF Control** | `F213 z = 24.2σ` · `0` NaNs · `1/300` shifted-sky nulls |
| **Gaia WCS Lock** | `10` stars (`ΔRA = 3.2 mas`, `ΔDec = -8.2 mas`) |
| **SED Fit & Brown-Dwarf Rejection** | `v_lrd` (`z_phot ≈ 2.2`) · M8–T6 brown dwarfs rejected by `ΔAICc = +153.6` |
| **Archival Check** | Legacy DR10-blank; nearest CatWISE 4.35" SW (unrelated galaxy) |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F062` | `26.891 AB` |
| `F106` | `26.376 AB` |
| `F129` | `25.969 AB` |
| `F158` | `24.397 AB` |
| `F184` | `23.769 AB` |
| `F213` | `22.739 AB` |

## Real Roman WFI Cutouts

![crd3_roman_f213.webp](images/crd3_roman_f213.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
