# Roman J022325.83-041256.6

**Four-band hot thermal supernova candidate in NASA Roman Space Telescope Program 1400 (`HLWAS XMM-LSS`, Dec 23–27, 2026)**

![4K Orbital Solar-Render of Roman J022325.83-041256.6](images/solar_render.png)

## Summary

- **Coordinates (ICRS):** `RA = 35.8576444°`, `Dec = -4.2157213°` (`02h 23m 25.83s, -04° 12' 56.6"`; all-band RMS `18.1 mas` across 10 Level-3 visits over `4.43 days`)
- **Survey / Skycell:** NASA Roman WFI Program `1400` (`HLWAS XMM-LSS`, skycell `035m03x33y33`, Dec 23–27, 2026)
- **4-Band Roman SED:** `F087 = 23.493 ± 0.020`, `F106 = 23.502 ± 0.015`, `F146 = 23.771 ± 0.012`, `F213 = 24.209 ± 0.039 AB` (`F087 − F213 = −0.716 mag`)
- **Thermal Photosphere Fit:** Observed-frame Planck blackbody **`T_obs = 5,820 ± 105 K`** (`χ² = 2.84 / 2 dof`, `p = 0.24`), matching rest-frame **`T_rest = 8,700–12,800 K`** at `z = 0.5–1.2`
- **Multi-Detector Confirmation:** `10` individual Level-4 exposures spanning **`5` independent WFI detectors** (`wfi12`, `wfi13`, `wfi14`, `wfi15`, `wfi17`) across multi-thousand-pixel dithers (`x = 284..3263 px`, `y = 157..3876 px`)
- **Raw Float32 Coadd Audit:** `F087 = 141.3σ`, `F106 = 93.7σ`, `F146 = 134.4σ`, `F213 = 19.8σ`; **`0` NaN pixels**, **`0` zero-weight pixels**, and **`0/300` shifted-sky null** in every band
- **Pre-Discovery Archival Blankness:** Completely undetected in empirically calibrated 8.2m Subaru HSC-SSP PDR3 (`g > 27.55`, `r > 26.41`, `z > 25.97 AB` at `3σ`; `|SNR| <= 0.66`; **`Δz >= 2.48 mag`** brightening) and DESI Legacy DR10 (`g > 26.42`, `r > 26.26`, `i > 25.76`, `z > 25.25 AB` at `3σ`; `|SNR| <= 0.78`), with every surrounding archival galaxy in a scale-matched `14.0"` field intact at its original pixel position
- **Novelty Check (2026-12-31):** `0` matches in live TNS (`30"` cone, verified against `AT 2026astn` positive control), SkyDex main + open PRs, CfA SIMBAD, NED (nearest `VVDS 020355107` at `7.2"` SE), ALeRCE/ZTF, CatWISE2020, Pan-STARRS DR2, arXiv, and OpenAlex
- **SkyDex Branch:** [`kevingil:finding/roman-p1400-j022325-041256`](https://github.com/kevingil/skydex/tree/finding/roman-p1400-j022325-041256)

## Observatory Verification (`14.0" × 14.0"`, North Up / East Left)

| Before · Subaru HSC-SSP PDR3 (`z > 25.97`) | Before · DESI DR10 (`z > 25.25`) | After · Roman `F087` (`141.3σ`) | After · Roman `F146` (`134.4σ`) |
| --- | --- | --- | --- |
| ![HSC-DR3](images/before_hsc.webp) | ![DR10](images/before_dr10.webp) | ![Roman F087](images/after_f087.webp) | ![Roman F146](images/after_f146.webp) |

## Reproduce

```bash
python3 -I code/reproduce.py
```
