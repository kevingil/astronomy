# Roman J034418.68-470503.5 (T5V)

**New 7-band ultracool `T5V` methane brown dwarf (`Teff ≈ 1,050 K`, `d ≈ 286 pc`, `Z ≈ -221 pc`) discovered in NASA Roman Space Telescope Program `1089` (`Horologium / NGC 1433`).**

![4K Closer-Up Photorealistic Solar-Render of Roman J034418.68-470503.5](images/solar_render.png)

## Summary

- **Coordinates (ICRS / Galactic):** `RA = 56.077844°`, `Dec = -47.084312°` (`l = 255.31°`, `b = -50.86°`)
- **Survey / Skycell:** NASA Roman WFI Program `1089`, skycell `056m46x52y31` (`2026 Nov 5–16`)
- **7-Band SED:** `F062 > 27.87` (`3σ` dropout), `F087 = 26.18`, `F106 = 23.50`, **`F129 = 23.08` (peak)**, `F158 = 23.49`, **`F184 = 24.24` (`J − F184 = −1.163 ± 0.088 mag` `H2O+CH4` trough)**, **`F213 = 23.84 AB` (`F184 − K = +0.403 mag` K-band recovery)**
- **Spectral Fit:** `T5V` (`1,050 K`, `d ≈ 286 pc`, `Z ≈ -221 pc`, `χ² = 7.15 / 5 dof`), rejecting smooth power-law (`ΔAICc = +338.2`), Planck blackbody (`2,800 K`, `ΔAICc = +250.8`), `L5V` (`+310.3`), and `M8V` (`+196.7`)
- **Multi-Epoch & Dither Lock:** `34` individual Level-4 detections spanning `11.27 days` and a **`1,887.2-pixel` silicon dither** on `wfi07` (`17/17` center-chip detections point-like, raw `F129 FWHM = 0.124″`, `0` NaN, `0` zero-weight, **`0/300` clean-sky nulls across all 5 NIR bands**)
- **Novelty:** Blank in DESI Legacy DR10 (`|SNR| <= 1.29`), `0` matches in SkyDex (`4,096` findings), Gaia DR3/DR4, IRSA CatWISE2020 (`<4″`), TIC, HSC, TNS, and OpenAlex
- **SkyDex Branch:** [`kevingil/skydex@add-roman-p1089-j034418-470503`](https://github.com/dexes-org/skydex/compare/main...kevingil:skydex:add-roman-p1089-j034418-470503?expand=1)

![7-Band Raw Float32 Verification of Roman J034418.68-470503.5](images/raw_7band_verify.png)

## Reproduce Offline

```bash
python3 -I code/reproduce.py
```
