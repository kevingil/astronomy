# Gaia DR4 Dormant Black Hole Zoo

[← Research](../README.md) · [Watch video (20 s)](video/gaia-dr4-zoo.mp4) · [Dataset](dataset.json)

![Gaia DR4 Dormant Black Hole Zoo close-up showing Oviraptor hitting its real published 2026.64 CE periastron at 0.24 AU beside the shared dormant black hole focus](images/preview.png)

A unified **1:1 physical-scale (AU)** 3D orbital comparison of **9 iconic dormant black hole binaries** drawn from **ESA Gaia DR4** (`gaiadr4.bh_two_body_orbit`, `arXiv:2612.04279v1`, 26 confirmed BHs) plus the extreme-eccentricity (`e = 0.964`) candidate **Oviraptor** (`Gaia DR4 5853`, `arXiv:2612.29369v1`), matching the exact Hubble/Gaia static sky-photograph opening and two-beat structure of [Omega Centauri](../omega-centauri/).

---

## Featured Systems & Verified Gaia DR4 Parameters

All 27 systems are cataloged in [`dataset.json`](dataset.json). The 9 systems visualized simultaneously on a shared central focus at identical 1:1 AU scale are:

| System | `M_BH` | Companion | Period `P` | Eccentricity `e` | Semi-Major Axis `a` | Published Periastron (`J2017.5`) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Gaia BH15** | `37.4 M☉` | Red Giant | `2,620.8 d` (`7.18 yr`) | `0.490` | `12.53 AU` | `2019.97 CE` | Confirmed DR4 |
| **Gaia BH3** | `31.1 M☉` | Metal-poor Giant | `4,399.6 d` (`12.05 yr`) | `0.739` | `16.67 AU` | `2018.16 CE` | Confirmed DR4 |
| **Gaia BH6** | `9.8 M☉` | Hot sdB (`18,000 K`) | `2,950.7 d` (`8.08 yr`) | `0.489` | `8.75 AU` | `2015.07 CE` | Confirmed DR4 |
| **Gaia BH2** | `8.89 M☉` | Red Giant | `1,276.9 d` (`3.50 yr`) | `0.517` | `4.94 AU` | `2016.13 CE` | Confirmed DR4 |
| **Gaia BH16** | `7.59 M☉` | Main Sequence | `925.5 d` (`2.53 yr`) | `0.905` | `3.79 AU` | `2017.75 CE` | Confirmed DR4 |
| **Gaia BH1** | `8.69 M☉` | Sun-like Star | `185.4 d` (`0.51 yr`) | `0.432` | `1.35 AU` | `2017.53 CE` | Confirmed DR4 |
| **Gaia BH21** | `10.24 M☉` | White Dwarf (`199 pc`) | `172.8 d` (`0.47 yr`) | `0.030` | `1.33 AU` | `2017.36 CE` | Confirmed DR4 |
| **Gaia BH4** | `8.89 M☉` | Main Sequence | `1.88 d` (`45 hr`) | `0.031` | `0.064 AU` | `2017.50 CE` | Confirmed DR4 |
| **Oviraptor\*** (`Gaia DR4 5853`) | `8.55 M☉` | K-type Star | `1,985.0 d` (`5.43 yr`) | `0.964` | `6.68 AU` (`r_p = 0.24 AU`) | `2015.77 CE` *(next: `2021.21`, `2026.64 CE`)* | Preprint (`arXiv:2612.29369v1`) |

---

## Two-Beat Visual Walkthrough (`video/gaia-dr4-zoo.mp4`, `20.0 s`)

| Static Sky Photo (`t = 0.0 s`, `2014.5 CE`) | Accumulating DR4 Tracks (`t = 5.0 s`, `2018.7 CE`) | 3D Orbital Reveal (`t = 12.0 s`, `AZ 43°`) | Real `2026.64 CE` Periastron (`t = 18.0 s`, `AZ 159°`) |
| --- | --- | --- | --- |
| ![Static sky photo at t=0](images/sky-photo-2d.png) | ![Accumulating DR4 astrometry](images/obs-tracks-2d.png) | ![3D orbital reveal](images/circle-3d.png) | ![Dark BH close-up at real 2026.64 CE periastron](images/bh-closeup.png) |

1. **Static 2D Photographic Time-Lapse of All Real Gaia DR4 Observations (`0.0 → 6.5 s`, `2014.5 → 2020.0 CE`):** Opens on a 100% locked 2D ESA Gaia Milky Way sky photograph (`FOV = 29.0 AU`, North UP / East LEFT) with **zero early trails, zero rings, zero ellipses, and zero BH overlays**—the 9 companion stars blend naturally as crisp pinpoint stars inside tiny `7.5 px` magenta finder circles. Over 6.5 seconds, **non-bloomed `1 px` magenta astrometric tracks and discrete Gaia epoch dots** accumulate cleanly across the entire 5.5-year Gaia DR4 baseline before the camera moves a single pixel.
2. **Smooth 165° 3D Circling & Unimodal Zoom Dive (`6.5 → 20.0 s`, `2020.0 → 2027.7 CE`):** Only once the simulated future begins does the camera gently ease out of rest (using Omega Centauri's exact zero-jerk unimodal bell curve) into a `165°` 3D circling dive (`29.0 → 2.45 AU`), revealing whisper-thin 3D Campbell orbits, subtle Solar System scale rings (`Earth 1 AU`, `Jupiter 5.2 AU`, `Saturn 9.5 AU`), the dark non-accreting dormant BH focus, and `Oviraptor*` hitting its **exact published `2026.64 CE` periastron** (`r = 0.24 AU, 229 km/s`) at `t = 18.0 s`.

---

## Data Verification & Honest Caveats

1. **100% Exact Published Orbits & Calendar Epochs (Zero Phase Shifting):** Every orbit's 3D shape, physical size (`a` in AU), eccentricity (`e`), period (`P`), and Campbell angles (`i`, `ω`, `Ω`) is solved directly from ESA Gaia DR4 (`arXiv:2612.04279v1`) and `arXiv:2612.29369v1`. **All 8 non-BH4 systems—including `Oviraptor*` (`T_p = 2015.772 CE → 2021.207 CE → 2026.641 CE`)—use their verbatim published `J2017.5 TCB` periastron epochs with zero phase shifting**, synchronized to the real Gaia DR4 observation baseline (`2014.5 → 2020.0 CE`).
2. **Shared-Focus Superposition (Not One Sky Patch):** In reality, these 9 black holes sit at **9 separate locations across the Milky Way** (`199 pc` for `BH21` out to `>2 kpc` for `BH15`). They are overlaid onto a single shared black hole focus at identical 1:1 AU scale solely to compare their true orbital geometries side-by-side; the starfield is a representative ESA Gaia Milky Way Galactic-disk tapestry rather than one real telescope pointing.
3. **Gaia BH4 Anti-Strobing Rate:** Because `Gaia BH4` orbits every `45 hr`, true-rate motion would spin `50–100` revolutions per second; it is held calm as a pinpoint star during the 2D observation phase and slowed smoothly once resolved during the close-up zoom.
4. **No Accretion Disk & Compact Dormant BH Marker:** All 9 Gaia DR4 systems are detached, dormant black holes with **no luminous accretion disk**. At AU orbital scales a `10–37 M☉` event horizon (`R_s = 30–110 km`) is strictly sub-pixel; the central dark shadow is shown as a minimal `0.008 AU` visual focus marker—8× smaller than the innermost real stellar orbit (`Gaia BH4`, `a = 0.064 AU`)—with subtle background Einstein lensing and no artificial halo.

---

## Reproducing the Render

The complete 27-system Gaia DR4 catalog lives in [`dataset.json`](dataset.json) and the C++17 + OpenMP raytracer and Python HUD compositor live in [`code/`](code/).

```bash
python3 code/render_cinema.py
```
