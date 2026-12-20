# Gaia DR4 Dormant Black Hole Zoo

[← Research](../README.md) · [Watch video (18 s)](video/gaia-dr4-zoo.mp4) · [Dataset](dataset.json)

![Gaia DR4 Dormant Black Hole Zoo close-up showing Oviraptor whipping past periastron at 0.24 AU beside the shared dormant black hole focus](images/preview.png)

A unified **1:1 physical-scale (AU)** 3D orbital comparison of **9 iconic dormant black hole binaries** drawn from **ESA Gaia DR4** (`gaiadr4.bh_two_body_orbit`, `arXiv:2612.04279v1`, 26 confirmed BHs) plus the extreme-eccentricity (`e = 0.964`) candidate **Oviraptor** (`Gaia DR4 5853`, `arXiv:2612.29369v1`), rendered in the same photographic two-beat visual style as [Omega Centauri](../omega-centauri/).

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
| **Oviraptor\*** (`Gaia DR4 5853`) | `8.55 M☉` | K-type Star | `1,985.0 d` (`5.43 yr`) | `0.964` | `6.68 AU` (`r_p = 0.24 AU`) | `2015.77 CE` *(next: `2021.21 CE`)* | Preprint (`arXiv:2612.29369v1`) |

---

## Two-Beat Visual Walkthrough (`video/gaia-dr4-zoo.mp4`, `18.0 s`)

| Phase 1: Calm 2D Sky Photo (`2015.1 CE`) | Phase 2: Slow 3D Reveal (`AZ 44°`) | Dark Lensed BH Close-Up (`AZ 141°`) |
| --- | --- | --- |
| ![Sky photo opening](images/sky-photo-2d.png) | ![3D orbital reveal](images/circle-3d.png) | ![Dark BH close-up](images/bh-closeup.png) |

1. **Photographic 2D Opening (`0.0 → 5.0 s`, `2014.5 → 2015.7 CE` at a serene `0.24 yr/s`):** Starts locked face-on in Earth's Gaia sky plane (`FOV = 29.0 AU`, North UP / East LEFT) with zero Solar System rings, zero full orbital ellipses, and zero black hole diagram overlays—showing only the 9 companion stars drifting calmly across a 32,000-star photographic Moffat-PSF starfield with delicate 9-px magenta finder circles and short fine real-motion slivers.
2. **Smooth 165° 3D Circling & Monotonic Zoom Dive (`5.0 → 18.0 s`, `29.0 → 2.45 AU`):** Eases smoothly out of rest into a 3D circling dive unveiling each system's true 3D Campbell orbital inclination (`i`, `ω`, `Ω`), subtle Solar System scale rings (`Earth 1 AU`, `Jupiter 5.2 AU`, `Saturn 9.5 AU`), `Oviraptor*`'s `0.24 AU / 229 km/s` slingshot, and a crisp dark Einstein-lensed dormant black hole focus.

---

## Data Verification & Honest Caveats (Important!)

Because this animation combines real astrometric solutions into a unified comparison view, here is an exact breakdown of what is **100% real observational data** versus **visualization conventions**:

1. **Real 3D Keplerian Orbits & Gaia DR4 Timeline:** Every orbit's 3D shape, size (`a` in AU), eccentricity (`e`), period (`P`), inclination (`i`), argument of periastron (`ω`), and longitude of ascending node (`Ω`) is solved directly via Kepler's equation from the published ESA Gaia DR4 Campbell elements (`arXiv:2612.04279v1` + `arXiv:2612.29369v1`). The clock starts at **`2014.5 CE`**, the real start of Gaia DR4's 66-month (`1,928 d`) observation baseline (`July 2014 – January 2020`).
2. **Exact Calendar Phases for 7 of 9 Systems:** `BH1`, `BH2`, `BH3`, `BH6`, `BH15`, `BH16`, and `BH21` are all evaluated at their **exact published `J2017.5 TCB` periastron epochs** (`2017.5 + t_periastron_days_j2017_5 / 365.25`), so their positions match the shown calendar dates (`2014.5 → 2022.2 CE`).
3. **Shared-Focus Superposition (Not One Sky Patch):** In reality, these 9 black holes sit at **9 completely separate locations across the Milky Way** (`199 pc` for `BH21` out to `>2 kpc` for `BH15`). They are overlaid onto a single shared black hole focus at identical 1:1 AU scale solely to compare their true orbital geometries side-by-side; the starfield is a representative Milky Way sky rather than one real telescope pointing.
4. **Two Cinematic Phase Adjustments in [`code/render_cinema.py`](code/render_cinema.py):**
   - **Oviraptor\* (`Gaia DR4 5853`):** Its published periastron epochs are `2015.77 CE` and `2021.21 CE` (`P = 5.435 yr`). In [`code/render_cinema.py`](code/render_cinema.py) (line 239), its periastron was shifted `~1.2 yr` earlier (`2021.21 → 2020.0 CE`) so its `0.24 AU` slingshot happens right at `t = 14.0 s` during the close-up framing.
   - **Gaia BH4 (`P = 45 hr`):** At `0.24–0.55 yr/s`, true-rate rendering would spin BH4 `50–100` revolutions per second (strobing blur), so it is held calm during Phase 1 and slowed smoothly during Phase 2 zoom.
5. **Optical Magnification:** Companion star PSF sizes and the central dormant BH shadow are enlarged solely for visibility at AU orbital scale.

---

## Reproducing the Render

The complete 27-system Gaia DR4 catalog lives in [`dataset.json`](dataset.json) and the C++17 + OpenMP raytracer and Python HUD compositor live in [`code/`](code/).

```bash
python3 code/render_cinema.py
```
