# Roman J035537.54-491711.5

**New 6-band high-redshift supernova candidate erupting over an ultra-faint `28.0 AB` red host galaxy in NASA Roman Space Telescope Program `1062` (`CAR-915: Early Demonstration of HLTDS`).**

![4K Orbital Solar-Render of Roman J035537.54-491711.5](images/solar_render.png)

## Summary

- **Coordinates (ICRS):** `RA = 58.906409°`, `Dec = -49.286541°` (`03:55:37.54 -49:17:11.5`, `b = -48.6°`)
- **Survey / Skycell:** NASA Roman WFI Program `1062` (`HLTDS`), skycell `057m50x35y54`
- **Epochs:** Pre-explosion `2026-09-29` (`v01001/v01002`, `MJD 61312.2`) → Discovery `2026-10-11` (`v02001/v02002`, `MJD 61324.8`; `Δt = 12.6 d`)
- **Combined 6-Band Difference Significance:** **`26.91σ`** quadrature (`+14.3σ` `F062`, `+9.5σ` `F087`, `+14.6σ` `F106`, `+12.9σ` `F129`, `+6.6σ` `F158`, `+2.5σ` `F184`)
- **Shifted-Sky Difference Nulls:** **`0/311`** (`F062`), **`0/311`** (`F087`), **`0/308`** (`F106`), **`0/304`** (`F129`), `1/308` (`F158`)
- **Detector-Dither Proof:** `0/24` Level-4 exposure detections on Sep 29 → `7/7` point-like (`is_extended = False`) Level-4 detections on Oct 11 across a **`100.6-pixel` silicon dither** on `wfi03`, locked on the sky to **`0.006″` over `3.4 hr`** (`< 2 mas/hr`)
- **Pre-Explosion Host & Archives:** Ultra-faint red compact host (`F062 = 29.77` → `F158/F184 = 27.98 AB`); completely blank in DESI Legacy DR10 (`|SNR| <= 0.82` across `g/r/i/z`), `0` matches in TNS (verified live against `AT 2026amvq`), SkyDex (`4,097` findings), IRSA CatWISE2020, MAST Gaia DR3/TIC/HSC, NED (`15″`), and OpenAlex
- **SkyDex Branch:** [`kevingil/skydex@add-roman-p1062-j035537-491711`](https://github.com/dexes-org/skydex/compare/main...kevingil:skydex:add-roman-p1062-j035537-491711?expand=1)

## 6-Band Raw Float32 Verification

| Filter | λ (μm) | Sep 29 Pre-Explosion (`2`-vis) | Oct 11 − Sep 29 Diff (`r=0.22″`) | Diff SNR (Null) | 3.4h Motion |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`F062`** | `0.620` | `29.77 AB` (`+2.7σ`) | **`27.43 ± 0.08 AB`** | **`+14.3σ`** (`0/311`) | `0.006″` |
| **`F087`** | `0.869` | `28.77 AB` (`+4.7σ`) | **`27.53 ± 0.11 AB`** | **`+9.5σ`** (`0/311`) | `0.019″` |
| **`F106`** | `1.060` | `28.26 AB` (`+7.7σ`) | **`26.93 ± 0.07 AB`** | **`+14.6σ`** (`0/308`) | `0.018″` |
| **`F129`** | `1.293` | `28.30 AB` (`+7.4σ`) | **`27.34 ± 0.08 AB`** | **`+12.9σ`** (`0/304`) | `0.006″` |
| **`F158`** | `1.577` | `27.98 AB` (`+10.4σ`) | **`27.82 ± 0.16 AB`** | **`+6.6σ`** (`1/308`) | `0.026″` |
| **`F184`** | `1.842` | `27.98 AB` (`+8.9σ`) | `28.90 ± 0.44 AB` | `+2.5σ` (`45/307`) | `0.020″` |

![6-Band x 4-Visit Raw Float32 Verification of Roman J035537.54-491711.5](images/raw_6band_verify.png)

## Reproduce Offline

```bash
python3 -I code/reproduce.py
```
