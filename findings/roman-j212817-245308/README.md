# Roman J212817.95-245308.3 — Ultracool T5V Methane Brown Dwarf (TD-4)

**SkyDex Submission:** [Merged on SkyDex (PR #5390)](https://github.com/macrogrants/skydex/pull/5390) · [Live Entry](https://skydex.org/roman-five-distant-methane-tdwarfs)

![Up-close 3D self-luminous T5V methane brown dwarf visualization and NASA Roman WFI cutouts of Roman J212817.95-245308.3](images/solar_render.png)

## Summary

`Roman J212817.95-245308.3` is an unreported, optically blank, isolated Milky Way thick-disk ultracool **`T5V` methane brown dwarf** (`Teff ≈ 1,050 K`, `d ≈ 245 pc`) discovered in NASA Roman WFI Program `1020` (`322m24x48y41`, observed `2026-12-03`) via its sharp `1.29 μm` J-band peak (`F129 = 22.85 AB`), deep `1.84 μm` `H2O + CH4` absorption trough (`J − F184 = -1.08 mag`), and `2.13 μm` K-band recovery (`F184 − F213 = +0.60 mag`).

Isolated Milky Way thick-disk field T5 brown dwarf in Program 1020 (`322m24x48y41`). Part of the 5,335-skycell Roman `F184` methane-trough search cohort reported in SkyDex PR #5390.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 322.074778°`, `Dec = -24.885633°` (`b = -45.3°`) |
| **Roman Program / Skycell** | Program `1020` · `322m24x48y41` (`2026-12-03`) |
| **Spectral Type / Teff / Distance** | `T5V` · `Teff ≈ 1,050 K` · `d ≈ 245 pc` |
| **Methane Trough Signature** | `F129 = 22.847` → `F184 = 23.932` (`J − F184 = -1.085m`) → `F213 = 23.332` (`+0.600m` K-recovery) |
| **Morphology** | `r50 = 0.108″`, `ellipticity = 0.088` (point source) |
| **L4 Exposure Verification** | `3` L4 visits on `wfi15` (`5.8x10.0 px` dither) |
| **Raw ASDF Control** | `F129 z = 42.2σ` (0/300 nulls) → `F184 z = 11.0σ` (3/300 nulls) |
| **Model Rejection** | Power-law rejected `ΔAICc = +129.7` · Blackbody rejected `ΔAICc = +79.6` |
| **Archival Check** | Legacy DR10-blank; 0 matches in 9 catalogs |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F087` | `25.182 AB` |
| `F106` | `23.31 AB` |
| `F129` | `22.847 AB` |
| `F158` | `23.299 AB` |
| `F184` | `23.932 AB` |
| `F213` | `23.332 AB` |

## Real Roman WFI Cutouts

![td4_roman_f129.webp](images/td4_roman_f129.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
