# Roman J151354.66+393140.4 — Ultracool T5V Methane Brown Dwarf (TD-5)

**SkyDex Submission:** [Merged on SkyDex (PR #5390)](https://github.com/macrogrants/skydex/pull/5390) · [Live Entry](https://skydex.org/roman-five-distant-methane-tdwarfs)

![Up-close 3D self-luminous T5V methane brown dwarf visualization and NASA Roman WFI cutouts of Roman J151354.66+393140.4](images/solar_render.png)

## Summary

`Roman J151354.66+393140.4` is an unreported, optically blank, isolated Milky Way thick-disk ultracool **`T5V` methane brown dwarf** (`Teff ≈ 1,050 K`, `d ≈ 276 pc`) discovered in NASA Roman WFI Program `1020` (`228p38x71y50`, observed `2026-10-25`) via its sharp `1.29 μm` J-band peak (`F129 = 23.05 AB`), deep `1.84 μm` `H2O + CH4` absorption trough (`J − F184 = -1.23 mag`), and `2.13 μm` K-band recovery (`F184 − F213 = +0.63 mag`).

Isolated Milky Way thick-disk field T5 brown dwarf in Program 1020 (`228p38x71y50`, repeated in overlapping skycell `228p38x50y71`). Part of the 5,335-skycell Roman `F184` methane-trough search cohort reported in SkyDex PR #5390.

## Key Measurements

| Property | Measurement |
|---|---|
| **Coordinates (ICRS)** | `RA = 228.477745°`, `Dec = +39.527897°` (`b = 58.2°`) |
| **Roman Program / Skycell** | Program `1020` · `228p38x71y50` (`2026-10-25`) |
| **Spectral Type / Teff / Distance** | `T5V` · `Teff ≈ 1,050 K` · `d ≈ 276 pc` |
| **Methane Trough Signature** | `F129 = 23.053` → `F184 = 24.285` (`J − F184 = -1.232m`) → `F213 = 23.656` (`+0.629m` K-recovery) |
| **Morphology** | `r50 = 0.111″`, `ellipticity = 0.049` (point source) |
| **L4 Exposure Verification** | `6` L4 visits on `wfi14` (`1882.4x20.3 px` dither) |
| **Raw ASDF Control** | `F129 z = 78.5σ` (0/300 nulls) → `F184 z = 21.6σ` (0/300 nulls) |
| **Model Rejection** | Power-law rejected `ΔAICc = +75.1` · Blackbody rejected `ΔAICc = +67.7` |
| **Archival Check** | Legacy DR10-blank; 0 matches in 9 catalogs; repeated in 228p38x50y71 |

## Multi-Band Photometry

| Roman WFI Filter | AB Magnitude |
|---|---|
| `F106` | `23.639 AB` |
| `F129` | `23.053 AB` |
| `F158` | `23.465 AB` |
| `F184` | `24.285 AB` |
| `F213` | `23.656 AB` |

## Real Roman WFI Cutouts

![td5_roman_f129.webp](images/td5_roman_f129.webp)

## Reproduce

```bash
python3 code/reproduce.py
```
