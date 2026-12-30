# Roman J021811.76-051710.6

**Fading 5-band hot blue transient (`T > 15,000 K`, `F087 = 22.61 AB`) discovered in NASA Roman Space Telescope Program 1400 (HLWAS XMM-LSS, Dec 23–27, 2026)**

- **SkyDex entry (merged):** [skydex.org/roman-p1400-j021811-051710](https://skydex.org/roman-p1400-j021811-051710) ([PR #5603](https://github.com/WoshuaJolk/skydex/pull/5603))
- **Coordinates (ICRS):** `RA = 34.548985°`, `Dec = -5.286272°` (`02h18m11.76s -05°17′10.6″`, skycell `035m06x51y58`)
- **Discovery Epoch:** `2026-12-23 08:34 UTC` to `2026-12-27 19:00 UTC` (`MJD 61398.5`, `4.29`-day baseline)

![Orbital Solar-Render and observatory verification cutouts of Roman J021811.76-051710.6](images/solar_render.png)

## Key Measurements

| Band / Epoch | Wavelength (μm) | Magnitude (AB) | SNR | Detections / Detectors |
|---|---:|---:|---:|---|
| Subaru HSC-DR3 `g / r / i` (pre-2021) | 0.47–0.77 | `> 24.86 / 25.07 / 24.76` (5σ) | `+1.29 / -0.83 / +0.87` | Blank (`1.0″` aperture) |
| Legacy DR10 `g / r / z` | 0.47–0.91 | `> 23.9 / 24.9 / 23.9` (5σ) | `-1.55 / +1.06 / 0.00` | Blank (`1.0″` aperture) |
| Roman P1400 `F087` (Dec 23–24) | 0.87 | `22.614 ± 0.023` | `85` (L4) / `405` (raw L3) | 6 L4 exp · 5 dets |
| Roman P1400 `F106` (Dec 25) | 1.06 | `23.053 ± 0.036` | `63` (L4) | 6 L4 exp · 5 dets |
| Roman P1400 `F129` (Dec 25) | 1.29 | `23.526 ± 0.049` | `49` (L4) | 6 L4 exp · 5 dets |
| Roman P1400 `F146` Pass 1 (Dec 23) | 1.46 | `23.575 ± 0.048` | `84` (L4) / `261` (raw L3) | 3 L4 exp · 3 dets |
| Roman P1400 `F146` Pass 2 (Dec 24) | 1.46 | `23.598 ± 0.018` | `82` (L4) | 3 L4 exp · 3 dets |
| Roman P1400 `F146` Pass 3 (Dec 27) | 1.46 | `23.671 ± 0.030` | `78` (L4) / `237` (raw L3) | 3 L4 exp · 3 dets |
| Roman P1400 `F213` (Dec 26) | 2.13 | `24.469 ± 0.193` | `10` (L4) | 4 L4 exp · 2 dets |

## Forensic Summary

- **31 individual Level-4 WFI exposures** across **8 independent detectors** (`wfi01, wfi02, wfi03, wfi04, wfi05, wfi06, wfi08, wfi11`) and all 5 filters, stationary to `< 17 mas` across `4.29 days`.
- **Rayleigh-Jeans thermal continuum:** `F087 - F213 = -1.855 mag` (`F_ν ∝ λ⁻¹·⁹¹`, `T_eff >= 15,000–25,000 K`).
- **Real-time monotonic 4.29-day `F146` fade:** `+0.1305 mag` raw float32 aperture drop (`+0.1257 mag` ZP-corrected against `N = 5` steady `SNR >= 30` field stars, `0/5` controls exceed, `+0.029 mag/day`); monotonic in L4 (`23.575 → 23.598 → 23.671 AB`).
- **Archival non-detection & PM-WD exclusion:** Completely absent in Subaru HSC-SSP PDR3 and Legacy DR10 (`|SNR| <= 1.55`), with zero blue `r < 23` stars within `30″`.
- **Reproduce offline:** `python3 code/reproduce.py`
