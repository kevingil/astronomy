# Draft SkyDex PR — `tic-45918514` (`CD-40 5673` / `Hen 3-349`)

**Draft PR:** https://github.com/macrogrants/skydex/pull/2870 (Live preview: https://skydex.org/pr/2870)
**Fork branch:** `kevingil:finding/tic-45918514` → `macrogrants/skydex:main`

## Title
`CD-40 5673 (Hen 3-349 / TIC 45918514): 31.11-day interacting emission-line binary candidate hiding in Gaia DR4 & TESS`

## Summary
- Bright (`G = 11.14`, `d ≈ 1.85 kpc`) unstudied Hα emission-line star (`CD-40 5673` / `Hen 3-349` / `WRAY 15-480`; 2 historical SIMBAD refs, 0 OpenAlex works) hiding as a candidate interacting binary behind conflicting Gaia DR4 ML labels (`53.5% ELL` vs `84.4% Be/γ Cas`; zero Gaia orbits due to `57.8%` RVS emission lines) and `86.6%` TESS MIT QLP spline-detrending erasure.
- Joint 11.50-year (`4,201.4 d`, ~135 orbits) Gaia DR4 (`132` transits, `2014–2020`) + MIT QLP TESS (`51,928` cadences, `2021–2025`) photometry locks `P_orb = 31.1089 ± 0.0041 d` (`Δφ₂ = 0.0133 rad`), proves unequal alternating minima (`−3.90%` vs `−2.90%`, `ΔBIC = +32.3`), and shows a `1.89×` red-rising ellipsoidal amplitude (`Gaia BP 2.04% → G 3.02% → RP 3.86%`, `TESS 3.73%`) on a `16,465 K` B star while the `16.3"` SW neighbor is flat at `0.35%`.
- Validated cleanly with `scripts/check_finding.py` (all hard checks CLEAR, 10 reproducible files attached including Gaia DR4 epoch photometry).
