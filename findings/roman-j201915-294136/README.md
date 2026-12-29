# Roman J201915.22-294136.7 — Compact Red F213 Candidate (CRD-4)

**SkyDex Submission:** [Merged on SkyDex (PR #5381)](https://github.com/macrogrants/skydex/pull/5381) · [Live Entry](https://skydex.org/roman-five-compact-red-f213-candidates)

![Up-close dusty high-z galaxy / Little Red Dot visualization and NASA Roman WFI cutouts of Roman J201915.22-294136.7](images/solar_render.png)

## Summary

`Roman J201915.22-294136.7` is an unreported, optically blank, diffraction-limited `2.13 μm` compact red source (`F213 = 23.12 ± 0.043 AB`, `F158 − F213 = +1.53 mag`, `r50 = 0.155″`, `ell = 0.064`) discovered in NASA Roman WFI Program `1020` (`305m31x48y66`, observed `2026-12-05`).

Isolated in Program 1020 (`305m31x48y66`), ~5.8′ east of `Roman J201848.69-294108.1` (`305m31x49y66`) in the same Program 1020 survey field (independent compact red galaxy at `z_phot ≈ 2.3`). Part of the 6,939-skycell Roman F213 search cohort reported in SkyDex PR #5381.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 304.813396°`, `Dec = -29.693517°` (`b = -30.9°`) |
| **Roman Program / Skycell** | Program `1020` · `305m31x48y66` (`2026-12-05`) |
| **F213 Brightness & Color** | `F213 = 23.123 ± 0.043 AB` · `F158 − F213 = +1.528` (`7` bands) |
| **Morphology** | `r50 = 0.155″`, `FWHM = 0.366″`, `ellipticity = 0.064` (point-like PSF) |
| **L4 Exposure Verification** | `6` L4 visits (`2` F213, `0/2` extended) on `wfi03,wfi06` (`2604.2x919.6 px` dither) |
| **Raw ASDF Control** | `F213 z = 34.4σ` · `0` NaNs · `0/300` shifted-sky nulls |
| **Gaia WCS Lock** | `37` stars (`ΔRA = 8.8 mas`, `ΔDec = 7.7 mas`) |
| **SED Fit & Brown-Dwarf Rejection** | `v_lrd` (`z_phot ≈ 2.3`) · M8–T6 brown dwarfs rejected by `ΔAICc = +136.9` |
| **Archival Check** | PS1-blank; nearest AllWISE 3.09" W (unrelated galaxy) |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F062` | `26.119 AB` |
| `F087` | `26.398 AB` |
| `F106` | `25.795 AB` |
| `F129` | `25.411 AB` |
| `F158` | `24.651 AB` |
| `F184` | `24.137 AB` |
| `F213` | `23.123 AB` |

## Real Roman WFI Cutouts

![crd4_roman_f213.webp](images/crd4_roman_f213.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
