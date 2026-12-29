# Roman J045649.25-561212.8 — Compact Red F213 Candidate (CRD-5)

**SkyDex Submission:** [Merged on SkyDex (PR #5381)](https://github.com/macrogrants/skydex/pull/5381) · [Live Entry](https://skydex.org/roman-five-compact-red-f213-candidates)

![Up-close dusty high-z galaxy / Little Red Dot visualization and NASA Roman WFI cutouts of Roman J045649.25-561212.8](images/solar_render.png)

## Summary

`Roman J045649.25-561212.8` is an unreported, optically blank, diffraction-limited `2.13 μm` compact red source (`F213 = 22.06 ± 0.009 AB`, `F158 − F213 = +1.49 mag`, `r50 = 0.166″`, `ell = 0.019`) discovered in NASA Roman WFI Program `1009` (`075m57x56y63`, observed `2026-12-04`).

Isolated in Program 1009 (`075m57x56y63`). Part of the 6,939-skycell Roman F213 compact-red search cohort reported in SkyDex PR #5381.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 74.205225°`, `Dec = -56.203559°` (`b = -38.0°`) |
| **Roman Program / Skycell** | Program `1009` · `075m57x56y63` (`2026-12-04`) |
| **F213 Brightness & Color** | `F213 = 22.063 ± 0.009 AB` · `F158 − F213 = +1.487` (`7` bands) |
| **Morphology** | `r50 = 0.166″`, `FWHM = 0.438″`, `ellipticity = 0.019` (point-like PSF) |
| **L4 Exposure Verification** | `16` L4 visits (`4` F213, `0/4` extended) on `wfi01` (`26.0x80.4 px` dither) |
| **Raw ASDF Control** | `F213 z = 185.2σ` · `0` NaNs · `0/300` shifted-sky nulls |
| **Gaia WCS Lock** | `9` stars (`ΔRA = 16.2 mas`, `ΔDec = -1.7 mas`) |
| **SED Fit & Brown-Dwarf Rejection** | `quenched` (`z_phot ≈ 5.1`) · M8–T6 brown dwarfs rejected by `ΔAICc = +260.5` |
| **Archival Check** | DES-blank; 0 matches in 10 catalogs |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F087` | `25.133 AB` |
| `F106` | `24.732 AB` |
| `F129` | `24.672 AB` |
| `F146` | `23.98 AB` |
| `F158` | `23.55 AB` |
| `F184` | `23.193 AB` |
| `F213` | `22.063 AB` |

## Real Roman WFI Cutouts

![crd5_roman_f213.webp](images/crd5_roman_f213.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
