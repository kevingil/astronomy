# Gaia BH27

[← Research](../README.md) · [Watch video (10 s)](video/gaia-bh27.mp4) · [Dataset](dataset.json)

![Gaia BH27 visible-light simulation showing the 16,260 K magnetic white dwarf orbiting a dormant 8.88 solar-mass black hole](images/preview.png)

Visible-light 3D optical simulation of **Gaia BH27**—a nearby dormant `8.88 M☉` black hole orbited by a `1.10 M☉` ultra-massive magnetic DQH white dwarf just **422 light-years** away in Hercules, whose 21.7-minute rotation clock exhibits an **81.3-minute light-travel-time (Rømer) delay** across its 16.28-year orbit.

---

## Verified Physical Parameters

| Parameter | Value | Source |
| --- | --- | --- |
| Constellation / Distance | Hercules · `129.4 pc` (`422.1 ly`) | El-Badry (Dec 2026, `arXiv:2612.05617v1`) |
| Black hole mass | `8.88 ± 0.26 M☉` (independent confirmation: `9.19 M☉`) | El-Badry (`arXiv:2612.05617v1`); Mathur (Dec 11, 2026) |
| Visible companion | `1.10 M☉` magnetic DQH white dwarf (`T_eff = 16,260 K`, blue-white) | El-Badry (Dec 2026) |
| Spin period & Rømer delay | `21.7 min` magnetic spot rotation · `81.3 min` peak-to-peak light-travel delay | ZTF + DECam + Gaia DR4 |
| Orbital period | `16.28 yr` (`e = 0.130`, angular semi-major axis `a₀ = 95.1 mas`) | Gaia DR4 astrometry |
| Accretion state | Completely dormant (no accretion disk, no X-ray/radio jet) | Non-interacting binary |

---

## What You See in [`video/gaia-bh27.mp4`](video/gaia-bh27.mp4)

- **Duration & Format:** `10.0 s` (`300 frames`, `1280×720 @ 30 fps`, H.264 `yuv420p`).
- **Visible-Light Optical Realism:** Renders the `16,260 K` blue-white magnetic white dwarf—pulsing subtly on its `21.7-minute` spin clock—sweeping around an invisible, completely dark `8.88 M☉` black hole against the Hercules Milky Way starfield.
- **Revealing the Invisible Black Hole:** Because Gaia BH27 has no glowing accretion disk, the dormant black hole is revealed physically through gravitational lensing of the background starfield and a whisper-thin dashed marker ring.

---

## Scientific Caveats

- **Preprint Status:** Announced in El-Badry (`arXiv:2612.05617v1`, Dec 2026; `v2` temporarily withdrawn Dec 7 pending collaborator review) and independently confirmed from public Gaia DR4 + ZTF + DECam data by Mathur (Dec 11, 2026, deriving `9.19 M☉`).
- **Optical Magnification:** At AU orbital scale, both the white dwarf (`R ~ 0.007 R☉`) and the `8.88 M☉` event horizon (`R_s ≈ 26 km`) would be strictly sub-pixel; their optical PSF glow and lensing shadow are enlarged solely so orbital motion and gravitational lensing are legible.

---

## Reproducing the Render

Verified orbital parameters are stored in [`dataset.json`](dataset.json) and the C++17 + OpenMP raytracer and Python HUD compositor live in [`code/`](code/).

```bash
python3 code/render_cinema.py
```
