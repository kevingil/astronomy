# Cygnus X-1 (HDE 226868)

[← Research](../README.md) · [Present-day video (14 s)](video/cygnus-x1.mp4) · [Future evolution video (28 s)](video/cygnus-x1-future.mp4) · [Dataset](dataset.json)

![Cygnus X-1 close-up of HDE 226868, braided L1 wind bridge, compact relativistic disk and helical jet](images/preview.png)

Photorealistic, visible-light 3D simulations of **Cygnus X-1**—the first confirmed stellar-mass black hole and the Milky Way's brightest persistent high-mass X-ray binary—rendered strictly at **1:1 true physical binary scale** from VLBA astrometry and multi-wavelength observations.

This folder contains **two companion animations**:

| Video | Duration | Resolution | What it shows |
| --- | --- | --- | --- |
| [`video/cygnus-x1.mp4`](video/cygnus-x1.mp4) | 14.0 s (420 frames) | 1280×720 @ 30 fps | **Present-day binary** (`84°` 3D circling glide): granulated `40.6 M☉` blue supergiant, braided L1 wind & bow shock, Doppler-beamed `~6.75 R☉` MRI accretion disk, and Prabu+ (2025) wind-bent helical synchrotron jet. |
| [`video/cygnus-x1-future.mp4`](video/cygnus-x1-future.mp4) | 28.0 s (840 frames) | 1280×720 @ 30 fps | **Future evolution (~90%+ likely fate)** (`+0.00 Myr → +14.0 Gyr` live clock): gradual Roche-lobe envelope stripping → `75,000 K` Wolf–Rayet star widening the orbit → quiet direct collapse → silent, strictly sub-pixel binary black hole (`~13 + 21.2 M☉`, no merger in a Hubble time). |

---

## Verified Physical Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Coordinates (ICRS) | `19h 58m 21.676s`, `+35° 12′ 05.78″` (Cygnus, near Sh2-101 Tulip Nebula) | Miller-Jones et al. (2021) |
| Distance | `2.22 ± 0.18 kpc` (`7,240 ± 590 ly`) | Miller-Jones et al. (2021, *Science*) |
| Black hole mass | `21.2 ± 2.2 M☉` (`R_s = 62.6 km`) | Miller-Jones et al. (2021) |
| Black hole spin | `a* > 0.9985` (near maximal) | Gou et al. (2014); Zhao et al. (2021) |
| Companion donor (`HDE 226868`) | `40.6 (+7.7 / −7.1) M☉`, O9.7 Iab supergiant (`31,138 K`, `R₁ = 22.3 R☉`, 96% Roche fill) | Miller-Jones et al. (2021) |
| Orbital period & separation | `P = 5.599829 d` (clockwise on sky), `a = 52.5 R☉` (`0.244 AU`), `e = 0.019`, `i = 27.5°` | Orosz et al. (2011); Miller-Jones et al. (2021) |
| Relativistic jet | Continuous radio/synchrotron jet helically bent by the supergiant's `~2,000 km/s` stellar wind | Prabu et al. (Dec 2025, `arXiv:2512.09645`) |
| Likely future fate (~90%+) | Wide non-merging binary BH (`~13 M☉ + 21.2 M☉`, `a ~ 116 R☉`, `t_merge ≫ 14 Gyr`); only ~4% merge within 13.8 Gyr | Neijssel et al. (2021, *ApJ*) |

---

## Visual Walkthrough & Keyframes

### 1. Present-Day Binary (`video/cygnus-x1.mp4`)

| Quadrature (`φ = 0.251`) | Close-up Bridge (`φ = 0.115`) | 2× Micro-Detail Crop |
| --- | --- | --- |
| ![Quadrature view](images/quadrature.png) | ![Close-up bridge](images/closeup-bridge.png) | ![2x detail crop](images/detail-crop.png) |

- **1:1 True Binary Scale:** The `40.6 M☉` blue supergiant (`22.3 R☉`) genuinely fills nearly half the `52.5 R☉` separation, stretching into a Roche teardrop with authentic **von Zeipel gravity darkening** cooling its L1 nozzle and **Eddington limb darkening** across its cellular radiative granulation. Meanwhile, the `21.2 M☉` event horizon (`62.6 km`) is **~95,000× smaller** than the star and rightly sub-pixel inside the blazing inner X-ray/UV core of its compact `~6.75 R☉` relativistic accretion disk.
- **Why the Jet Curves:** Cygnus X-1 launches a steady relativistic radio/synchrotron jet (not a one-off gamma-ray burst). As imaged by VLBA + EVN (Prabu et al., Dec 2025), the supergiant's fierce `~2,000 km/s` stellar wind pushes the outflow sideways while the 5.60-day orbital motion sweeps that push through `360°`, twisting the jet into a translucent rotating helix.

### 2. Future Evolution — ~90%+ Likely Fate (`video/cygnus-x1-future.mp4`)

| Roche Stripping (`+1.05 Myr`) | Wolf–Rayet Widening (`+1.55 Myr`) | Quiet Direct Collapse (`+1.72 Myr`) | Silent Binary BH (`+14.0 Gyr`) |
| --- | --- | --- | --- |
| ![Roche stripping](images/future-stripping.png) | ![Wolf-Rayet phase](images/future-wolf-rayet.png) | ![Direct collapse](images/future-collapse.png) | ![Silent binary BH](images/future-silent-bbh.png) |

- **`0.0–4.0 s` (`+0.00 → +0.55 Myr`):** Opens continuously from the present-day supergiant (`96% → 100%` Roche fill).
- **`4.0–11.0 s` (`+0.55 → +1.25 Myr`):** Rapid Roche-lobe overflow flares the disk and jets while peeling off the supergiant's hydrogen envelope into a translucent swirling circumbinary nebula as the star shrinks (`22.3 → 3.8 R☉`).
- **`11.0–17.0 s` (`+1.25 → +1.70 Myr`):** The exposed `~75,000 K` blue-violet Wolf–Rayet helium core blasts fierce winds that widen the orbit (`a: 52.5 → 112 R☉`), causing wind accretion to weaken naturally.
- **`17.0–21.5 s` (`+1.70 → +1.75 Myr`):** Quiet direct collapse (failed supernova) shrinks the `3.8 R☉` Wolf–Rayet core radially inward to zero with only a subtle puff of escaping wind, while the original BH's disk starves and jets fade.
- **`21.5–28.0 s` (`+2 Myr → +14.0 Gyr`):** Strictly true-to-scale silent dark binary black hole (`~13 M☉` + `21.2 M☉`, `a = 116 R☉`, `P = 24.8 d`, `t_merge ≫ 14 Gyr`). Neither black hole is artificially inflated; delicate dashed finder rings (`R_s = 38 km` & `63 km`, sub-pixel) and whisper-thin Keplerian orbits track the two invisible bodies alongside their subtle ~5 px physical microlensing shimmers.

---

## Scientific Caveats

- **Jet visibility & bend scale:** Synchrotron jet brightness is boosted for visible-light legibility, and its wind-driven curvature is mildly accented near the binary so the Prabu+ (2025) helical deflection is legible inside the same frame as the 0.244 AU binary.
- **Compressed evolutionary time:** In `cygnus-x1-future.mp4`, Myr-scale stellar evolution and the Gyr-scale dark binary phase are smoothly compressed onto a single 28 s timeline while preserving exact 1:1 spatial scale.

---

## Reproducing the Renders

Source code lives in [`code/`](code/) alongside the verified observational catalog in [`dataset.json`](dataset.json). Requirements: `g++` (C++17 + OpenMP), `python3` (`numpy`, `Pillow`), and `ffmpeg`.

```bash
# Present-day 14 s binary animation
python3 code/render_cinema.py

# 28 s future evolution animation (update BASE_DIR / paths if running outside studio)
python3 code/render_future.py
```
