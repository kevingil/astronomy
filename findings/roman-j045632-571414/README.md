# Roman J045632.57-571414.2 — Ultracool T6V Methane Brown Dwarf (TD-3)

**SkyDex Submission:** [Merged on SkyDex (PR #5390)](https://github.com/macrogrants/skydex/pull/5390) · [Live Entry](https://skydex.org/roman-five-distant-methane-tdwarfs)

![Up-close 3D self-luminous T6V methane brown dwarf visualization and NASA Roman WFI cutouts of Roman J045632.57-571414.2](images/solar_render.png)

## Summary

`Roman J045632.57-571414.2` is an unreported, optically blank, isolated Milky Way thick-disk ultracool **`T6V` methane brown dwarf** (`Teff ≈ 950 K`, `d ≈ 150 pc`) discovered in NASA Roman WFI Program `1009` (`075m57x49y44`, observed `2026-10-31`) via its sharp `1.29 μm` J-band peak (`F129 = 22.36 AB`), deep `1.84 μm` `H2O + CH4` absorption trough (`J − F184 = -1.95 mag`), and `2.13 μm` K-band recovery (`F184 − F213 = +1.02 mag`).

Isolated Milky Way thick-disk field T6 brown dwarf in Program 1009 (`075m57x49y44`). Part of the 5,335-skycell Roman `F184` methane-trough search cohort reported in SkyDex PR #5390.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 74.135723°`, `Dec = -57.237289°` (`b = -38.1°`) |
| **Roman Program / Skycell** | Program `1009` · `075m57x49y44` (`2026-10-31`) |
| **Spectral Type / Teff / Distance** | `T6V` · `Teff ≈ 950 K` · `d ≈ 150 pc` |
| **Methane Trough Signature** | `F129 = 22.358` → `F184 = 24.308` (`J − F184 = -1.950m`) → `F213 = 23.285` (`+1.023m` K-recovery) |
| **Morphology** | `r50 = 0.109″`, `ellipticity = 0.033` (point source) |
| **L4 Exposure Verification** | `12` L4 visits on `wfi15` (`14.9x25.2 px` dither) |
| **Raw ASDF Control** | `F129 z = 181.3σ` (0/300 nulls) → `F184 z = 25.7σ` (4/300 nulls) |
| **Model Rejection** | Power-law rejected `ΔAICc = +194.1` · Blackbody rejected `ΔAICc = +185.7` |
| **Archival Check** | DES-blank at center; nearest DES 2.97" S unrelated; 0 optical/Gaia/2MASS/VHS matches |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F106` | `22.995 AB` |
| `F129` | `22.358 AB` |
| `F146` | `22.679 AB` |
| `F158` | `22.825 AB` |
| `F184` | `24.308 AB` |
| `F213` | `23.285 AB` |

## Real Roman WFI Cutouts

![td3_roman_f129.webp](images/td3_roman_f129.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
