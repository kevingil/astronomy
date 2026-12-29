# Roman J201848.69-294108.1 — Compact Red F213 Candidate (CRD-2)

**SkyDex Submission:** [Merged on SkyDex (PR #5381)](https://github.com/macrogrants/skydex/pull/5381) · [Live Entry](https://skydex.org/roman-five-compact-red-f213-candidates)

![Up-close dusty high-z galaxy / Little Red Dot visualization and NASA Roman WFI cutouts of Roman J201848.69-294108.1](images/solar_render.png)

## Summary

`Roman J201848.69-294108.1` is an unreported, optically blank, diffraction-limited `2.13 μm` compact red source (`F213 = 22.83 ± 0.032 AB`, `F158 − F213 = +2.00 mag`, `r50 = 0.155″`, `ell = 0.057`) discovered in NASA Roman WFI Program `1020` (`305m31x49y66`, observed `2026-12-05`).

Isolated in Program 1020 (`305m31x49y66`), ~5.8′ west of `Roman J201915.22-294136.7` (`305m31x48y66`) in the same Program 1020 survey field (independent foreground/background galaxy at `z_phot ≈ 3.9`). Part of the 6,939-skycell Roman F213 search cohort reported in SkyDex PR #5381.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 304.702895°`, `Dec = -29.685588°` (`b = -30.8°`) |
| **Roman Program / Skycell** | Program `1020` · `305m31x49y66` (`2026-12-05`) |
| **F213 Brightness & Color** | `F213 = 22.829 ± 0.032 AB` · `F158 − F213 = +1.997` (`7` bands) |
| **Morphology** | `r50 = 0.155″`, `FWHM = 0.393″`, `ellipticity = 0.057` (point-like PSF) |
| **L4 Exposure Verification** | `7` L4 visits (`3` F213, `0/3` extended) on `wfi03` (`1887.6x2013.3 px` dither) |
| **Raw ASDF Control** | `F213 z = 52.4σ` · `0` NaNs · `0/300` shifted-sky nulls |
| **Gaia WCS Lock** | `59` stars (`ΔRA = 3.9 mas`, `ΔDec = 5.4 mas`) |
| **SED Fit & Brown-Dwarf Rejection** | `quenched` (`z_phot ≈ 3.9`) · M8–T6 brown dwarfs rejected by `ΔAICc = +265.7` |
| **Archival Check** | PS1-blank; 0 matches in 12 catalogs |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F062` | `26.582 AB` |
| `F087` | `26.265 AB` |
| `F106` | `25.706 AB` |
| `F129` | `25.288 AB` |
| `F158` | `24.826 AB` |
| `F184` | `23.712 AB` |
| `F213` | `22.829 AB` |

## Real Roman WFI Cutouts

![crd2_roman_f213.webp](images/crd2_roman_f213.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
