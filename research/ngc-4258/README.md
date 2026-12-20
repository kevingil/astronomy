# NGC 4258 (Messier 106) — Supermassive Black Hole & Warped Maser Disk

[← Research](../README.md) · [Watch video (18 s)](video/ngc-4258.mp4) · [Dataset](dataset.json)

![NGC 4258 warped molecular accretion disk, bipolar AGN jet, inner nuclear orbits and 367 real Argon+ 2007 water masers](images/preview.png)

One unbroken, continuous **18-second cosmic flight** from real optical imagery of the spiral galaxy **Messier 106 (NGC 4258)** across five orders of magnitude in scale (`50,000 pc → 0.54 pc`) through **7,800 smoothly moving 3D bulge & nuclear stars** directly into the iconic **Reid et al. (2019) warped sub-parsec molecular accretion disk** and **367 real VLBI 22 GHz water maser spots** orbiting its `3.98 × 10⁷ M☉` supermassive black hole.

---

## Verified Physical Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Galaxy / Distance | NGC 4258 (M106, Canes Venatici) · `7.576 ± 0.11 Mpc` (`24.7 Mly`) | Reid et al. (2019, *ApJL* 886, L27) |
| SMBH mass & true scale | `3.98 ± 0.04 × 10⁷ M☉` (`R_s = 0.79 AU`, strictly sub-pixel at maser-disk scale) | Humphreys et al. (2013); Reid et al. (2019) |
| Warped molecular disk | `r = 0.14 – 0.29 pc` (`3.8 – 7.9 mas`), thin Keplerian disk (`v_orb ≈ 750–1,100 km/s`) | Reid et al. (2019) |
| Real VLBI water masers | `367` observed `22 GHz` H₂O maser spots (`redshifted` East / left, `systemic` center, `blueshifted` West / right) | Argon et al. (2007, *ApJ* 659, 1040) |
| Bipolar AGN jet alignment | Inner radio/X-ray jet at `PA ≈ −3° to −7°` (NNW, leaning top-right in North-UP / East-LEFT frame), bending into M106's anomalous arms (`PA = −43°`) | Cecil et al. (2000); Krause et al. (2007) |
| Optical galaxy plates | Pixel-aligned SDSS DR9 (`60.8 kpc`) + NASA/ESA Hubble `heic1302a` (`6.98 kpc`, rotated `+34.4°` CCW, `r = +0.9220`) | SDSS DR9; NASA/ESA Hubble |

---

## Continuous Flight Walkthrough (`video/ngc-4258.mp4`, `18.0 s`)

| Bulge Diffusion (`t = 2.5 s`, `FOV 1.4 kpc`) | 3D Nuclear Cluster (`t = 3.0 s`, `FOV 391 pc`) | Deep Core Rush (`t = 3.5 s`, `FOV 104 pc`) | Maser Disk Arrival (`t = 6.0 s`, `FOV 1.26 pc`) |
| --- | --- | --- | --- |
| ![Bulge diffusion](images/t25-bulge.png) | ![Nuclear cluster](images/t30-cluster.png) | ![Deep core rush](images/t35-nuclear.png) | ![Maser disk arrival](images/t6-arrival.png) |

- **True Astronomical Orientation Locked End-to-End (North UP, East LEFT):** The full M106 galaxy (`PA ≈ 150°`), the approaching northern AGN jet (`PA ≈ −7.3°`, leaning upper-right NNW), and the 367 real maser spots (redshifted East on the left, blueshifted West on the right) remain geometrically locked to real sky orientation throughout the entire dive.
- **Zero-Hitch Global $C^\infty$ Dive (`50 kpc → 0.54 pc`):** Uses a single strictly monotonic log-FOV curve with `double`-precision 3D projection across `7,800` log-spaced bulge/nuclear stars (`0.05 pc → 3,300 pc`), banking smoothly into `38°` inclination with Keplerian disk shear, `22` fast inner nuclear stars, Lense–Thirring frame-dragging streamlines, and streaming jet knots already in continuous motion from frame 0.
- **Strictly True-to-Scale SMBH:** Unlike common exaggerated illustrations, the `3.98 × 10⁷ M☉` event horizon (`0.79 AU`) stays strictly sub-pixel inside the luminous inner AGN engine (`r ~ 0.14 pc` inner molecular rim), showing what actually drives the warp and waves right inside the disk.

---

## Scientific Caveats

- **Invisible 22 GHz Masers & Jet Enhancement:** Water masers emit at 22 GHz radio (invisible to the human eye) and are rendered as subtle glowing tracers on the dusty molecular disk; the bipolar synchrotron/X-ray jet is enhanced so its orientation relative to M106's anomalous arms is visible in optical light.
- **VLBI Baseline:** Real VLBI monitoring captures `~1%` of the `~836 yr` inner orbital period; the animation accelerates Keplerian flow (`+26 yr/s`) to visualize disk rotation, spiral density waves, and inner nuclear orbits.

---

## Reproducing the Render

All 367 real Argon+ (2007) VLBI maser coordinates and Reid+ (2019) warp parameters live in [`dataset.json`](dataset.json); the C++17 + OpenMP raymarcher and Python compositor live in [`code/`](code/). *(Note: re-rendering the opening optical zoom also requires the pixel-aligned SDSS DR9 + Hubble `heic1302a` M106 plates referenced by `SCRATCH_HIPS` in [`code/render_cinema.py`](code/render_cinema.py).)*

```bash
python3 code/render_cinema.py
```
