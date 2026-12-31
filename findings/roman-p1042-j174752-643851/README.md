# Roman J174752.10+643850.8

**Chromatically cooling multi-program extragalactic supernova candidate in NASA Roman WFI Programs 1042 & 1096 (North Ecliptic Pole)**

- **Coordinates (ICRS):** `RA = 266.967081°`, `Dec = +64.647432°` (`b = +31.1°`)
- **Discovery Date:** `2026-12-30`
- **SkyDex Submission:** [WoshuaJolk/skydex#5768](https://github.com/WoshuaJolk/skydex/pull/5768)
- **Offline Verification:** `python3 -I code/reproduce.py`

![Native 4K Solar-Render of Roman J174752.10+643850.8 in its real P1042 field](images/solar_render.png)

*Additional renders: [Unlabeled 4K Solar-Render](images/solar_render_clean.png) · [Photorealistic 16:9 blog header](images/blog_header_photoreal.jpg)*

## Evidence

In a zero-artifact Level-4 interior multi-epoch transient search across NASA Roman Space Telescope Program 1042 (`936` `F146` exposures, `1.64 million` interior `150 < x, y < 3938` detections) in the North Ecliptic Pole (`|b| = 31.1 deg`), **Roman J174752.10+643850.8** (`RA = 266.967081 deg`, `Dec = +64.647432 deg`) emerged as a clean, stationary, chromatically evolving extragalactic supernova independently confirmed by a second Roman program (`Program 1096`).

Five independent forensic tests establish a genuine astrophysical supernova rather than an instrumental artifact, detector defect, moving Solar System body, or Galactic variable star:

1. **Multi-program, 7-detector Level-4 confirmation:** Across `126` in-silicon Level-4 exposures from two independent Roman programs (`P1042` from Oct 24 to Nov 15 and `P1096` on Nov 28–29, 2026), the transient is cleanly detected `112` times across **7 distinct WFI detectors** (`WFI10`, `WFI11`, `WFI12`, `WFI14`, `WFI15`, `WFI17`, `WFI18`) at completely different pixel coordinates on each detector. Every epoch shows consistent diffraction-limited point-source morphology (median `r50 = 0.136"` across all three bands) and tight astrometric lock (median separation `32 mas`, max `97 mas` across `36` days, `< 3 mas/day`), excluding cosmic rays, persistence, bad pixels, and Solar System movers. (One `P1096` exposure on `2026-11-29T09:24:19` shows a cosmic-ray hit `0.282"` from the target at `21.60 AB`; it is preserved in `l4_exposures.csv` with `flag=cr_outlier_d028` and excluded from weighted means.)
2. **Textbook wavelength-ordered supernova light curve:** Shorter wavelengths peak and fade first while longer wavelengths continue rising:
   - **`F062` (`0.62 um`, rest-frame UV/blue):** rises from `25.49 ± 0.16 AB` (`Oct 24`) through `25.15 ± 0.09` (`Oct 27`) to a clear maximum of **`24.98 ± 0.09 AB`** (`Oct 31–Nov 1`, day `+7.9`), then turns over and fades monotonically by **`+0.51 mag`** through `25.06` (`Nov 6`), `25.24` (`Nov 11`), back to **`25.50 ± 0.17 AB`** (`Nov 15`, day `+22.4`).
   - **`F146` (`1.46 um`, rest-frame optical):** rises smoothly and monotonically by **`-0.81 mag`** across paired detectors at every epoch: `24.78 ± 0.04` (`Oct 24`, `WFI10+12`) → `24.42 ± 0.03` (`Oct 27`, `WFI17+18`) → `24.26 ± 0.03` (`Oct 31`, `WFI10+12`) → `24.13 ± 0.02` (`Nov 6`, 4 exp `WFI17+18`) → **`23.97 ± 0.03 AB`** (`Nov 11–15`, `WFI17+18+11`), with Kron magnitudes tracking in lockstep (`24.74 → 24.06 AB`).
   - **`F184` (`1.84 um`, rest-frame red/NIR):** starts **undetected** on `Oct 24` (`ABS` in both `WFI10` and `WFI12`, raw pixel `SNR = 1.86σ`, `> 25.1 AB`), emerges at `24.64 ± 0.19` (`Oct 27`), brightens monotonically through `24.29` (`Oct 31–Nov 6`), `24.06` (`Nov 11`), `23.94` (`Nov 15`), and reaches **`23.84 ± 0.015 AB`** across **`78` independent `P1096` exposures** on `Nov 28–29` (`WFI12, 14, 15, 17, 18`), a total rise of `>= 1.26 mag`.
3. **Strong monotonic chromatic cooling (`Δ(F062 − F146) = +0.81 mag`):** At matched epochs, the observed `F062 − F146` color remains roughly constant during the early rise (`+0.72` Oct 24, `+0.73` Oct 27, `+0.72` Oct 31) and then **reddens monotonically after UV maximum**: `+0.93 ± 0.06` (`Nov 6`) → `+1.28 ± 0.09` (`Nov 11`) → **`+1.53 ± 0.17 mag`** (`Nov 15`). This cooling rate (`+0.056 mag/day` past `F062` peak) combined with the `~12–28 day` observer-frame peak lag from `0.62 um` to `1.46–1.84 um` is the classic photospheric cooling signature of an expanding extragalactic supernova at cosmological redshift (`z ~ 0.8–1.5`, where observed `F062` probes rest-frame `~0.25–0.34 um` UV line-blanketing while `F146/F184` probe rest-frame `R/I`).
4. **Raw Level-2 float32 pixel & difference-image verification:** Direct aperture measurements on calibrated Level-2 float32 `_cal.asdf` frames confirm `0` NaN pixels and `0` bad `DO_NOT_USE` DQ flags in the `5×5` target core across all three `F146` epochs (`Oct 24 WFI10`: `14.47σ`; `Oct 31 WFI12`: `23.60σ`; `Nov 11 WFI18`: `34.97σ`), and `1.86σ` (blank) in `Oct 24 F184 WFI10`. Reprojecting `Oct 24` and `Nov 11` `F146` onto a common North-up, East-left `10.0"` grid via a 6-term quadratic local WCS (median residual `0.025–0.049 px` = `3–5 mas`) and matching the exposure zero-point directly on the steady `22.3 AB` neighboring galaxy `4.2"` west yields a zero-point-matched flux ratio of **`2.275×` (`ΔF146 = -0.892 mag`)**. In the resulting `Nov 11 − Oct 24` difference image, the steady `4.2"` west galaxy cancels cleanly while the supernova leaves a crisp **`16.31σ`** positive point-source residual with **`0/300`** random shifted-sky apertures exceeding the target flux (max null `8.00σ`).
5. **Pre-discovery archival blankness:** In DESI Legacy Imaging Surveys DR10 (`g, r, z` FITS cutout), 200 random sky apertures establish empirical `3σ` upper limits of `g > 25.77`, `r > 24.64`, and `z > 23.90 AB`, with zero target signal (`g SNR = +0.31`, `r SNR = -0.19`, `z SNR = -1.47`). No Gaia DR3 star lies within `3"`, and no star with `PM > 50 mas/yr` lies within `30"`.

## Measured

| Program | Filter | Epoch (UTC) | Day (`Δt`) | Clean `N` | Detectors | Weighted PSF AB | Median Kron AB | Median `r50` |
|---|---|---|---:|---:|---|---:|---:|---:|
| P1042 | `F062` | 2026-10-24 | `0.00` | 1 | WFI12 | `25.492 ± 0.156` | `25.563` | `0.092"` |
| P1042 | `F062` | 2026-10-27 | `3.20` | 2 | WFI17, 18 | `25.152 ± 0.088` | `25.336` | `0.090"` |
| P1042 | `F062` | 2026-10-31 / 11-01 | `7.92` | 2 | WFI10, 12 | **`24.985 ± 0.091`** | `25.140` | `0.095"` |
| P1042 | `F062` | 2026-11-06 | `13.32` | 4 | WFI17, 18 | `25.057 ± 0.059` | `25.164` | `0.104"` |
| P1042 | `F062` | 2026-11-11 | `18.89` | 2 | WFI17, 18 | `25.244 ± 0.089` | `25.267` | `0.107"` |
| P1042 | `F062` | 2026-11-15 | `22.37` | 1 | WFI11 | `25.499 ± 0.169` | `25.062` | `0.163"` |
| P1042 | `F146` | 2026-10-24 | `0.00` | 2 | WFI10, 12 | `24.777 ± 0.044` | `24.742` | `0.155"` |
| P1042 | `F146` | 2026-10-27 | `3.20` | 2 | WFI17, 18 | `24.423 ± 0.034` | `24.451` | `0.132"` |
| P1042 | `F146` | 2026-10-31 | `7.91` | 2 | WFI10, 12 | `24.264 ± 0.032` | `24.175` | `0.150"` |
| P1042 | `F146` | 2026-11-06 | `13.31` | 4 | WFI17, 18 | `24.130 ± 0.019` | `24.071` | `0.151"` |
| P1042 | `F146` | 2026-11-11 | `18.89` | 2 | WFI17, 18 | **`23.965 ± 0.025`** | `24.058` | `0.124"` |
| P1042 | `F146` | 2026-11-15 | `22.37` | 1 | WFI11 | `23.973 ± 0.036` | `24.120` | `0.108"` |
| P1042 | `F184` | 2026-10-24 | `0.00` | 0 (2 ABS) | WFI10, 12 | `> 25.1` (raw `1.86σ`) | — | — |
| P1042 | `F184` | 2026-10-27 | `3.19` | 1 | WFI18 | `24.639 ± 0.192` | `24.820` | `0.139"` |
| P1042 | `F184` | 2026-10-31 | `7.90` | 1 | WFI10 | `24.286 ± 0.156` | `24.781` | `0.095"` |
| P1042 | `F184` | 2026-11-06 | `13.30` | 4 | WFI17, 18 | `24.291 ± 0.073` | `24.587` | `0.120"` |
| P1042 | `F184` | 2026-11-11 | `18.88` | 2 | WFI17, 18 | `24.064 ± 0.088` | `24.319` | `0.136"` |
| P1042 | `F184` | 2026-11-15 | `22.36` | 1 | WFI11 | `23.935 ± 0.112` | `24.110` | `0.122"` |
| P1096 | `F184` | 2026-11-28 | `35.79` | 41 | WFI12, 14, 15, 17, 18 | `23.845 ± 0.020` | `24.016` | `0.145"` |
| P1096 | `F184` | 2026-11-29 | `36.34` | 37 | WFI12, 14, 15, 18 | **`23.824 ± 0.021`** | `23.905` | `0.152"` |

**Matched-epoch `F062 − F146` color cooling:** `+0.72 ± 0.16` (Oct 24) → `+0.73 ± 0.09` (Oct 27) → `+0.72 ± 0.10` (Oct 31) → `+0.93 ± 0.06` (Nov 6) → `+1.28 ± 0.09` (Nov 11) → **`+1.53 ± 0.17 mag`** (Nov 15).

## Interpretation and Caveats

- **Likely physical nature:** The combination of a blank pre-discovery optical/NIR site (`g > 25.77 AB`), `~20–36 day` observer-frame rise times, wavelength-ordered peak sequence (`F062` → `F146` → `F184`), and `+0.81 mag` post-UV-peak reddening strongly favors a high-redshift (`z ~ 0.8–1.5`) supernova (Type Ia near/past rest-UV peak or luminous Type II/SLSN) with an undetected ultra-faint (`g > 25.8 AB`) host galaxy (the nearest resolved neighbor in Roman `F146` is a faint `~25.3 AB` source `2.49"` east, while a bright `22.3 AB` galaxy lies `4.21"` west).
- **Competing explanations & open tests:** A flaring obscured high-redshift AGN/blazar or tidal disruption event (TDE) is disfavored by the rapid `+0.81 mag` UV-to-NIR cooling (TDEs typically maintain near-constant blue color and AGN rarely peak-and-fade in `F062` in 22 days while monotonically rising in `F184`), but cannot be 100% excluded without a late-time (`2027`) Roman `F146`/`F184` epoch confirming full fade back below `25.5 AB` or extraction of the existing `P1042` Roman WFI `PRISM` / `GRISM` slitless exposures covering this NEP pointing.
- **Post-Nov-29 coverage:** A `2026-12-14` `P1042` visit falls off-chip (`y = -378 px` on `WFI03`), so `Nov 29` (`P1096`) is currently the latest on-silicon imaging epoch in MAST.
