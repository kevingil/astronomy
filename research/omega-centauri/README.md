# Omega Centauri Core (NGC 5139 IMBH Candidate)

[← Research](../README.md) · [Watch video (28 s)](video/omega-centauri.mp4) · [Dataset](dataset.json)

![Omega Centauri IMBH finale at 7.6 million km FOV showing the true 1:1 scale 306,911 km Schwarzschild event horizon shadow of the 40,000 Msun IMBH bending the core starfield into a real General Relativistic Einstein ring](images/preview.png)

Hubble/JWST-style visible-light 3D volumetric simulation of the inner 3″ core of **Omega Centauri (NGC 5139)**—the Milky Way's most massive globular cluster (`~10⁷` stars, likely the stripped nucleus of a dwarf galaxy)—tracking **370 real oMEGACat II HST core stars** and the **7 fast-moving central stars (`A`–`G`)**, followed by a single continuous **100% true 1:1 physical-scale** General Relativity dive across **5.8 orders of magnitude** (`5.40″` = `29,320 AU` → `7,500,000 km`) down to the real `306,911 km` event horizon shadow.

---

## Verified Physical Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Cluster / Distance | NGC 5139 (Centaurus) · `5.43 kpc` (`17,700 ly`) | Baumgardt & Vasiliev (2021) |
| IMBH mass constraints | `≳ 8,200 M☉` (2024 HST 2D) → `≳ 16,600 M☉` (2026 JWST 3D); `39,000–47,000 M☉` preferred N-body (`40,000 M☉` fiducial model) | Häberle et al. (2024, *Nature*); Goold et al. (2026) |
| True 1:1 horizon & shadow (`40,000 M☉`) | Schwarzschild radius `R_s = 118,130 km` (`0.00079 AU`) · Shadow radius `2.598 R_s = 306,911 km` (`0.00205 AU`) | Exact Schwarzschild GR (`zero magnification`) |
| Real core star catalog | `370` real oMEGACat II high-quality HST core stars (`F606W–F814W` colors) + `7` fast central stars (`A`–`G`, up to `128.7 km/s` 3D) | Zenodo `10.5281/zenodo.11104046` (Häberle et al. 2024) |
| Observed HST baseline | `20.6 yr` (`2002.5 – 2023.1 CE`) across inner `3″` (`~0.08 pc`) | HST ACS/WFC + WFC3/UVIS |
| Accretion state | Deeply quiescent / dark (`log L/L_Edd < −12`, no visible accretion disk) | Chen et al. (2026) JWST & radio/X-ray upper limits |

---

## Visual Walkthrough (`video/omega-centauri.mp4`, `28.0 s`)

| Locked 2D HST Photo (`2012.8 CE`) | 3D Core & Sub-Pixel IMBH (`AZ 26°`, `0.02 pc`) | Emerging GR Einstein Lens (`FOV 1.1 AU`) | True 1:1 `306,911 km` Shadow (`FOV 7.6M km`) |
| --- | --- | --- | --- |
| ![Locked 2D HST sky photo](images/earth-2d.png) | ![3D circling core view with sub-pixel IMBH](images/circle-3d.png) | ![Emerging real GR Einstein lens before shadow resolves](images/gr-lens-emerging.png) | ![True 1:1 306,911 km Schwarzschild shadow and real Einstein ring](images/imbh-closeup.png) |

1. **Locked 2D Earth / HST Observations (`0.0 → 4.2 s`, `2002.5 → 2023.1 CE`):** The camera stays 100% locked face-on in Earth's sky plane (North UP, East LEFT) with zero rotation, zero zoom, and zero model overlays—showing the real 20.6-year Hubble proper-motion arcs of stars `A`–`G` in crisp magenta against the real oMEGACat II starfield.
2. **Smooth Zero-Jerk 3D Core Circling (`4.2 → 14.0 s`):** Right as the observed baseline ends and illustrative 3D bound orbits (`40,000 M☉` fiducial potential) begin, the camera eases smoothly out of rest into a `305°` 3D orbit through `370` real core stars + `3,400` depth-distributed Plummer/King cluster stars. At arcsecond/AU core scales, the IMBH stays **honestly sub-pixel** (`R_s = 118,130 km`), marked only by a minimal 4-tick crosshair.
3. **True 1:1 Powers-of-Ten Dive to the Real `306,911 km` Shadow (`14.0 → 28.0 s`, `583,000×` total zoom):** Continuing unbroken inward as the live scale bar transitions `pc → AU → km`, the exact General Relativistic Einstein ring ($\theta_E = \sqrt{2 R_s / D_{\text{cam}}}$) visibly bends surrounding globular-cluster stars *before* the shadow resolves (`t ≈ 19–22 s`), culminating at `FOV = 7,500,000 km` where the **true 1:1 `306,911 km` dark shadow** (`log L/L_Edd < −12`, no accretion disk) sits inside a live `362 px` real Einstein ring.

---

## Scientific Caveats

- **Short Observed Arcs & Unknown `z` Depths:** Twenty years of HST monitoring cover only `<1–3%` of century-scale core orbits; the cyan 3D continuation curves and line-of-sight `z` depths are physically consistent illustrations sampled from a King/Plummer core profile (`40,000 M☉` fiducial mass), clearly distinguished from the solid magenta real HST arcs.
- **Active IMBH Debate:** While the 7 fast stars strongly favor a central IMBH (`≳ 16,600 M☉`, `39,000–47,000 M☉` preferred by N-body models), pulsar timing and dynamical studies still debate an extended central cluster of stellar-mass black holes as an alternative explanation.
- **100% True 1:1 Shadow Scale (Zero Magnification):** Unlike typical schematic diagrams, the event horizon shadow (`306,911 km` for `40,000 M☉`) and Einstein radius ($R_E = \sqrt{2 R_s D_{\text{cam}}}$) use **zero optical magnification**—which is why the IMBH remains invisible/sub-pixel among the fast stars until the camera flies `583,000×` deeper into the core. (At the `16,600 M☉` 3D lower limit, the true shadow would be `2.4×` smaller at `127,400 km`.)

---

## Reproducing the Render

Verified oMEGACat II star positions, photometry, and fast-star vectors live in [`dataset.json`](dataset.json); the 3D volumetric ray-lensing engine and HUD compositor live in [`code/`](code/).

```bash
python3 code/render_cinema.py
```
