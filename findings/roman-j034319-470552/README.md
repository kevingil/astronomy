# Roman J034319.18-470552.4 — Ultracool T4V Methane Brown Dwarf (TD-2)

**SkyDex Submission:** [Merged on SkyDex (PR #5390)](https://github.com/macrogrants/skydex/pull/5390) · [Live Entry](https://skydex.org/roman-five-distant-methane-tdwarfs)

![Up-close 3D self-luminous T4V methane brown dwarf visualization and NASA Roman WFI cutouts of Roman J034319.18-470552.4](images/solar_render.png)

## Summary

`Roman J034319.18-470552.4` is an unreported, optically blank, isolated Milky Way thick-disk ultracool **`T4V` methane brown dwarf** (`Teff ≈ 1,150 K`, `d ≈ 274 pc`) discovered in NASA Roman WFI Program `1089` (`056m46x31y46`, observed `2026-11-05`) via its sharp `1.29 μm` J-band peak (`F129 = 22.50 AB`), deep `1.84 μm` `H2O + CH4` absorption trough (`J − F184 = -1.13 mag`), and `2.13 μm` K-band recovery (`F184 − F213 = +0.59 mag`).

Isolated Milky Way thick-disk field T4 brown dwarf in Program 1089 (`056m46x31y46`, repeated in overlapping skycell `056m46x54y31`). Part of the 5,335-skycell Roman `F184` methane-trough search cohort reported in SkyDex PR #5390.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 55.829905°`, `Dec = -47.097900°` (`b = -50.8°`) |
| **Roman Program / Skycell** | Program `1089` · `056m46x31y46` (`2026-11-05`) |
| **Spectral Type / Teff / Distance** | `T4V` · `Teff ≈ 1,150 K` · `d ≈ 274 pc` |
| **Methane Trough Signature** | `F129 = 22.499` → `F184 = 23.630` (`J − F184 = -1.131m`) → `F213 = 23.039` (`+0.591m` K-recovery) |
| **Morphology** | `r50 = 0.111″`, `ellipticity = 0.046` (point source) |
| **L4 Exposure Verification** | `21` L4 visits on `wfi07,wfi08` (`2300.5x3970.4 px` dither) |
| **Raw ASDF Control** | `F129 z = 112.4σ` (0/300 nulls) → `F184 z = 26.5σ` (0/300 nulls) |
| **Model Rejection** | Power-law rejected `ΔAICc = +74.5` · Blackbody rejected `ΔAICc = +65.8` |
| **Archival Check** | DES-blank at center; nearest DES galaxy 3.04" S unrelated; repeated in 056m46x54y31 |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F106` | `23.121 AB` |
| `F129` | `22.499 AB` |
| `F158` | `22.864 AB` |
| `F184` | `23.63 AB` |
| `F213` | `23.039 AB` |

## Real Roman WFI Cutouts

![td2_roman_f129.webp](images/td2_roman_f129.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
