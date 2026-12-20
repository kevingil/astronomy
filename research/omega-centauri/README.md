# Omega Centauri Core (NGC 5139 IMBH Candidate)

[← Research](../README.md) · [Watch video (16 s)](video/omega-centauri.mp4) · [Dataset](dataset.json)

![Omega Centauri 3D oblique circling view showing the 7 fast central stars and pinned 20.6-year HST arcs](images/preview.png)

Hubble/JWST-style visible-light 3D volumetric simulation of the inner 3″ core of **Omega Centauri (NGC 5139)**—the Milky Way's most massive globular cluster (`~10⁷` stars, likely the stripped nucleus of a dwarf galaxy)—tracking **370 real oMEGACat II HST core stars** and the **7 fast-moving central stars (`A`–`G`)** whose velocities exceed the cluster escape speed and point to a dormant intermediate-mass black hole (IMBH).

---

## Verified Physical Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Cluster / Distance | NGC 5139 (Centaurus) · `5.43 kpc` (`17,700 ly`) | Baumgardt & Vasiliev (2021) |
| IMBH mass lower limit | `≳ 8,200 M☉` (2024 HST proper motions) → `≳ 16,600 M☉` (Dec 2026 JWST/NIRSpec 3D velocities) | Häberle et al. (2024, *Nature*); JWST/NIRSpec (2026) |
| Real core star catalog | `370` real oMEGACat II high-quality HST core stars (`F606W–F814W` colors) + `7` fast central stars (`A`–`G`, up to `128.7 km/s` 3D) | Zenodo `10.5281/zenodo.11104046` (Häberle et al. 2024) |
| Observed HST baseline | `20.6 yr` (`2002.5 – 2023.1 CE`) across inner `3″` (`~0.08 pc`) | HST ACS/WFC + WFC3/UVIS |
| Accretion state | Deeply quiescent / dark (`log L/L_Edd < −12`, no visible accretion disk) | Radio & X-ray upper limits |

---

## Two-Beat Visual Walkthrough (`video/omega-centauri.mp4`, `16.0 s`)

| Phase 1: Locked 2D HST Sky Photo (`2012.8 CE`) | Phase 2: Slow 3D Core Circling (`AZ 23°`) | Dormant IMBH Close-Up (`AZ 161°`) |
| --- | --- | --- |
| ![Locked 2D HST sky photo](images/earth-2d.png) | ![3D circling core view](images/circle-3d.png) | ![Dormant IMBH lensing close-up](images/imbh-closeup.png) |

1. **Locked 2D Earth / HST Observations (`0.0 → 4.2 s`, `2002.5 → 2023.1 CE`):** The camera stays 100% locked face-on in Earth's sky plane (North UP, East LEFT) with zero rotation, zero zoom, and zero model overlays—showing the real 20.6-year Hubble proper-motion arcs of stars `A`–`G` in crisp magenta against the real oMEGACat II starfield.
2. **Smooth Zero-Jerk 3D Circling & Monotonic 10× Zoom (`4.2 → 16.0 s`):** Right as the observed baseline ends and illustrative 3D bound orbits (`40,000 M☉` fiducial potential) begin, the camera eases smoothly out of rest into a slow `165°` 3D circling orbit and strictly unimodal `10×` zoom (`10.80″ → 1.08″`) through `370` real core stars + `3,400` depth-distributed Plummer/King cluster stars.
3. **Dormant IMBH Lensing Close-Up (`13.0 → 16.0 s`):** Glides past the inner fast stars into a tight circling orbit around the realistically dark, quiescent IMBH (`log L/L_Edd < −12`), where 3D foreground stars cross cleanly in front of the shadow while background golden cluster stars warp via exact per-pixel Schwarzschild deflection into live tangential Einstein arcs.

---

## Scientific Caveats

- **Short Observed Arcs & Unknown `z` Depths:** Twenty years of HST monitoring cover only `<1–3%` of century-scale core orbits; the cyan 3D continuation curves and line-of-sight `z` depths are physically consistent illustrations sampled from a King/Plummer core profile (`40,000 M☉` fiducial mass), clearly distinguished from the solid magenta real HST arcs.
- **Active IMBH Debate:** While the 7 fast stars strongly favor a central IMBH (`≳ 16,600 M☉`), pulsar timing and dynamical studies still debate an extended central cluster of stellar-mass black holes as an alternative explanation.
- **Optical Shadow Scale:** At the `10×` close-up (`0.005 pc / 1,030 AU` scale bar), the IMBH shadow (`R_s ≈ 0.0008 AU` for `40,000 M☉`) is optically magnified solely so its Schwarzschild gravitational lensing of the golden cluster stars is visible.

---

## Reproducing the Render

Verified oMEGACat II star positions, photometry, and fast-star vectors live in [`dataset.json`](dataset.json); the 3D volumetric ray-lensing engine and HUD compositor live in [`code/`](code/).

```bash
python3 code/render_cinema.py
```
