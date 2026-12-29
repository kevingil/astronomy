# Roman J092225.08+264816.6 — Ultracool T5V Methane Brown Dwarf (TD-1)

**SkyDex Submission:** [Merged on SkyDex (PR #5390)](https://github.com/macrogrants/skydex/pull/5390) · [Live Entry](https://skydex.org/roman-five-distant-methane-tdwarfs)

![Up-close 3D self-luminous T5V methane brown dwarf visualization and NASA Roman WFI cutouts of Roman J092225.08+264816.6](images/solar_render.png)

## Summary

`Roman J092225.08+264816.6` is an unreported, optically blank, isolated Milky Way thick-disk ultracool **`T5V` methane brown dwarf** (`Teff ≈ 1,050 K`, `d ≈ 262 pc`) discovered in NASA Roman WFI Program `1020` (`142p27x66y41`, observed `2026-12-05`) via its sharp `1.29 μm` J-band peak (`F129 = 22.89 AB`), deep `1.84 μm` `H2O + CH4` absorption trough (`J − F184 = -1.44 mag`), and `2.13 μm` K-band recovery (`F184 − F213 = +0.41 mag`).

Isolated Milky Way thick-disk field T5 brown dwarf in Program 1020 (`142p27x66y41`, repeated in second epoch `142p27x41y34` after 7.7 d). Part of the 5,335-skycell Roman `F184` methane-trough search cohort reported in SkyDex PR #5390.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 140.604482°`, `Dec = +26.804618°` (`b = 44.1°`) |
| **Roman Program / Skycell** | Program `1020` · `142p27x66y41` (`2026-12-05`) |
| **Spectral Type / Teff / Distance** | `T5V` · `Teff ≈ 1,050 K` · `d ≈ 262 pc` |
| **Methane Trough Signature** | `F129 = 22.890` → `F184 = 24.327` (`J − F184 = -1.437m`) → `F213 = 23.912` (`+0.415m` K-recovery) |
| **Morphology** | `r50 = 0.114″`, `ellipticity = 0.053` (point source) |
| **L4 Exposure Verification** | `6` L4 visits on `wfi03` (`1.5x1988.8 px` dither) |
| **Raw ASDF Control** | `F129 z = 140.4σ` (1/300 nulls) → `F184 z = 23.2σ` (2/300 nulls) |
| **Model Rejection** | Power-law rejected `ΔAICc = +384.8` · Blackbody rejected `ΔAICc = +268.2` |
| **Archival Check** | Legacy DR10-blank; 0 matches in 9 catalogs; repeated in 2nd epoch 142p27x41y34 (7.7d) |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F087` | `25.675 AB` |
| `F106` | `23.306 AB` |
| `F129` | `22.89 AB` |
| `F158` | `23.324 AB` |
| `F184` | `24.327 AB` |
| `F213` | `23.912 AB` |

## Real Roman WFI Cutouts

![td1_before_legacy.webp](images/td1_before_legacy.webp)
![td1_roman_f129.webp](images/td1_roman_f129.webp)
![td1_roman_f184.webp](images/td1_roman_f184.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
