# Roman J035457.76-485830.6 (T5V/T6V)

**New 6-band distant Milky Way thick-disk ultracool `T5V/T6V` methane brown dwarf (`Teff ≈ 1,000–1,050 K`, `d ≈ 253–331 pc`, `Z ≈ -190 to -248 pc`) discovered in NASA Roman Space Telescope Program `1062` (`CAR-915 HLTDS`).**

![4K Closer-Up Photorealistic Solar-Render of Roman J035457.76-485830.6](images/solar_render.png)

## Summary

- **Coordinates (ICRS / Galactic):** `RA = 58.740666°`, `Dec = -48.975167°` (`l = 257.43°`, `b = -48.65°`)
- **Survey / Skycell:** NASA Roman WFI Program `1062`, skycell `057m50x37y58` (`2026 Sep 29 – Oct 11`)
- **6-Band SED:** `F062 > 29.14` (`0/8` L4 dropout; `F062 − F129 > +5.80 mag`), `F087 = 26.13`, `F106 = 23.84`, **`F129 = 23.34` (peak)**, `F158 = 23.82` (`J − H = −0.475 mag`), **`F184 = 24.74 AB` (`J − F184 = −1.397 mag` `H2O+CH4` trough)** — a `3.82 mag` fainter color twin of the spectroscopically confirmed T7.0 benchmark `CWISE J035231.84-491059.4` blindly recovered in the same `P1062` survey
- **Spectral Fit:** `T5V` (`1,050 K`, `d ≈ 331 pc`, `Z ≈ -248 pc`, `χ² = 0.78 / 4 dof`; `T6V` `χ² = 3.03 / 4`, `d ≈ 253 pc`), rejecting smooth power-law (`ΔAICc = +402.5`), Planck blackbody (`3,090 K`, `ΔAICc = +315.0`), `L5V` (`+431.1`), and `M8V` (`+268.3`)
- **40-Exposure & 3,153-px Dither Lock:** `40/40` NIR L4 detections (`0/8` `F062`) across `4` visits (`12.86 d`) and `4` detector positions spanning **`3,153` pixels** on `wfi09`, raw float32 `25.2–287.9σ` (`0` NaN, `0` zero-W, **`0/300` clean-sky nulls across all 5 detected bands**, `F129 FWHM = 0.124″`)
- **Novelty:** DESI DR10 `g/r/i` blank (`|SNR| <= 0.99`), `0` matches in SkyDex (`4,097` findings), IRSA CatWISE2020 (`<10″`), Gaia DR3/TIC, TNS, and OpenAlex
- **SkyDex Branch:** [`kevingil/skydex@add-roman-p1062-j035457-485831`](https://github.com/dexes-org/skydex/compare/main...kevingil:skydex:add-roman-p1062-j035457-485831?expand=1)

![6-Band Raw Float32 Verification of Roman J035457.76-485830.6](images/raw_6band_verify.png)

## Reproduce Offline

```bash
python3 -I code/reproduce.py
```
