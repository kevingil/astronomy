# Draft SkyDex PR — `tic-45918514`

**Draft PR:** https://github.com/macrogrants/skydex/pull/2870 (Live preview: https://skydex.org/pr/2870)
**Fork branch:** `kevingil:finding/tic-45918514` → `macrogrants/skydex:main`

## Title
`Add TIC 45918514 (TYC 7698-1777-1): 31.11-day composite ellipsoidal giant binary candidate`

## Summary
- Blindly detected in NASA TESS Sector 111 Full-Frame Images and independently verified across 6 official MIT QLP sectors (`51,928` cadences, `1,787.6 d`) + 7 TESSCut sectors through Dec 2026 (`2,102.8 d`) + independent Gaia DR3 chromatic photometry (`603` transits).
- `P_orb = 31.1103 ± 0.0103 d` (`P/2 = 15.5552 d`, `10.54%` peak-to-peak in QLP `SAP_FLUX`, `86.6%` erased by QLP spline detrending), with unequal minima (`-3.90%` vs `-2.90%`, `ΔBIC = +33.1`), `0/1,000` shuffled nulls exceeding `0.0363` vs `LS = 0.8487`, and `0.0025 rad` phase lock over ~57 orbits.
- Red-rising Gaia DR3 photometric RMS (`BP 1.47% → G 2.21% → RP 2.69%`, control neighbor `16.3"` SW flat at `0.35%`) + composite SED (`B−V = +0.28`, `V−K = +2.18`, `d ≈ 1.82 kpc`) favor a tidally distorted cool giant with a hotter luminous companion.
- Validated cleanly with `scripts/check_finding.py`.
