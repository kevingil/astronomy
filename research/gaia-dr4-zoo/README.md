# Gaia DR4 Dormant Black Hole Zoo

[← Research](../README.md) · [Watch video (24 s)](video/gaia-dr4-zoo.mp4) · [Dataset](dataset.json)

![Gaia DR4 Dormant Black Hole Zoo deep close-up showing Gaia BH4 orbiting outside live Schwarzschild Einstein arcs bending the Milky Way starfield around the dormant black hole](images/preview.png)

A unified **1:1 physical-scale (AU)** 3D orbital comparison of **9 iconic dormant black hole binaries** drawn from **ESA Gaia DR4** (`gaiadr4.bh_two_body_orbit`, `arXiv:2612.04279v1`, 26 confirmed BHs) plus the extreme-eccentricity (`e = 0.964`) candidate **Oviraptor** (`Gaia DR4 5853`, `arXiv:2612.29369v1`), matching the exact static sky-photograph opening and continuous 3D dive of [Omega Centauri](../omega-centauri/).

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

## Visual Walkthrough (`video/gaia-dr4-zoo.mp4`, `24.0 s`)

| Static Sky Photo (`t = 0.0 s`, `2014.5 CE`) | Accumulating DR4 Tracks (`t = 5.0 s`, `2018.7 CE`) | Real `2026.64 CE` Periastron (`t = 16.5 s`, `FOV 2.0 AU`) | Live Schwarzschild Lensing (`t = 23.2 s`, `FOV 0.22 AU`) |
| --- | --- | --- | --- |
| ![Static sky photo at t=0](images/sky-photo-2d.png) | ![Accumulating DR4 astrometry](images/obs-tracks-2d.png) | ![Oviraptor real 2026.64 CE periastron](images/bh-closeup.png) | ![Deep dormant BH Einstein lensing close-up](images/preview.png) |

1. **Static 2D Photographic Time-Lapse of All Real Gaia DR4 Observations (`0.0 → 6.5 s`, `2014.5 → 2020.0 CE`):** Opens on a 100% locked 2D ESA Gaia Milky Way sky photograph (`FOV = 29.0 AU`, North UP / East LEFT) with **zero early trails, zero rings, zero ellipses, and zero BH overlays**—the 9 companion stars blend naturally as crisp pinpoint stars inside tiny `7.5 px` magenta finder circles. Over 6.5 seconds, **non-bloomed `1 px` magenta astrometric tracks and discrete Gaia epoch dots** accumulate cleanly across the entire 5.5-year Gaia DR4 baseline before the camera moves a single pixel.
2. **Unbroken 235° 3D Dive to Live Schwarzschild Gravitational Lensing (`6.5 → 24.0 s`, `2020.0 → 2031.4 CE`):** Once the simulated future begins, a single unimodal zero-jerk zoom glides smoothly from `29.0 AU → 0.22 AU` while circling `0° → 235°`: passing through all 9 whisper-thin 3D Campbell orbits and `Oviraptor*`'s **exact published `2026.64 CE` periastron** (`r = 0.24 AU, 229 km/s`) at `t = 16.5 s`, then diving seamlessly inside to **`Gaia BH4`** (`0.064 AU`, `45 hr`) where the steady `~8.4°/s` orbital glide bends the `96,000`-star Milky Way background and spiral dust lanes into live curved Einstein arcs and inverted counter-images around the dark dormant black hole.

---

## Data Verification & Honest Caveats

1. **100% Exact Published Orbits & Calendar Epochs (Zero Phase Shifting):** Every orbit's 3D shape, physical size (`a` in AU), eccentricity (`e`), period (`P`), and Campbell angles (`i`, `ω`, `Ω`) is solved directly from ESA Gaia DR4 (`arXiv:2612.04279v1`) and `arXiv:2612.29369v1`. **All 8 non-BH4 systems—including `Oviraptor*` (`T_p = 2015.772 CE → 2021.207 CE → 2026.641 CE`)—use their verbatim published `J2017.5 TCB` periastron epochs with zero phase shifting**, synchronized to the real Gaia DR4 observation baseline (`2014.5 → 2020.0 CE`).
2. **Shared-Focus Superposition (Not One Sky Patch):** In reality, these 9 black holes sit at **9 separate locations across the Milky Way** (`199 pc` for `BH21` out to `>2 kpc` for `BH15`). They are overlaid onto a single shared black hole focus at identical 1:1 AU scale solely to compare their true orbital geometries side-by-side; the starfield is a representative ESA Gaia Milky Way Galactic-disk tapestry rather than one real telescope pointing.
3. **Gaia BH4 Anti-Strobing Rate:** Because `Gaia BH4` orbits every `45 hr`, true-rate motion would spin `50–100` revolutions per second; it is held calm as a pinpoint star during the 2D observation phase and slowed smoothly once resolved during the close-up zoom.
4. **No Accretion Disk & Magnified Dormant BH Lens:** All 9 Gaia DR4 systems are detached, dormant black holes with **no luminous accretion disk**. At AU orbital scales a `10–37 M☉` event horizon (`R_s = 30–110 km`) is strictly sub-pixel; the central dark shadow (`0.0095 AU`) and Einstein lensing radius (`0.028 AU`) are fixed 3D visual focus markers—growing purely by natural camera perspective while remaining well inside `Gaia BH4`'s `0.064 AU` orbit—so gravitational light bending can be observed directly.

---

## Reproducing the Render

The complete 27-system Gaia DR4 catalog lives in [`dataset.json`](dataset.json) and the C++17 + OpenMP raytracer and Python HUD compositor live in [`code/`](code/).

```bash
python3 code/render_cinema.py
```
