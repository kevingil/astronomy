# Pre-Registered Archival Search Protocol: Kilonovae & Uncataloged Supernovae in TESS FFIs

- **Hunt:** Skydex `kilonovae-in-tess` (*"Kilonovae hiding in TESS"*, requested by Ashley Villar)
- **Frozen Date (UTC):** 2026-12-18
- **Status:** Frozen prior to inspecting any Wave 1 real-sky light curves or candidate lists.

---

## 1. Frozen Detector Architecture

- **Primary Frozen Detector:** `v17_villar_vraenn_glrt:VillarVraennGlrtDetectorV17` (`version = 17.0`), combining:
  1. **Variable-Star-Free Quiet-Off-Target CPM Cleaner** (`v12`–`v16`): dead/off-CCD pixel masking, quiet-sky 2D quadratic polynomial + column-strap median subtraction (per-orbit symmetric), and quiet-pixel-only full-band-normalized SVD high-pass + first-difference ridge regression (zero global `J_all` off-target variable-star leakage).
  2. **Local Shift-Invariant (Dipole-Orthogonal) IVW 7×7 ePSF Extractor** (`v13`–`v16`): frame-by-frame joint weighted least squares on `[P(x, y), ∂x I_0, ∂y I_0]` cancelling sub-pixel thermal pointing-drift dipoles while preserving monopole point-source flux (`~1.00–1.02×` white-noise cost), with a gradient-guarded 5-point sub-pixel stencil (`max_infl = 1.18`).
  3. **Dual-Track Gap-Exact Matched-Filter GLRT** (`v14`–`v16`):
     - **Track A (Kilonovae & Fast Transients):** Per-orbit reduction (zero downlink steps) with zero-weight edge padding and compact `[1, t]`-orthogonal templates (`kn_fast`, `kn_mid`, `kn_red_orb`), unbiased off-target empirical red-noise calibration (`red_pct = 50`), and excess-only concurrent-epoch off-target spatial whitening.
     - **Track B (Red KNe & Supernovae):** Full-sector symmetric orbit-cleaned reduction with `kn_red` and 5 SN rise/peak/plateau/decay templates (`slope_ridge = 0.02` on monotonic hinges).
  4. **Physical Multi-Stage Impostor Vetoes:** Matched-filter 2D IVW PSF-wing offset veto, diffuse Earthshine & high-SNR dipole checks, persistence-gated stationary-subtracted outer-ring 3D moving-asteroid veto (`±7.5d`, `0.35–1.95 px/d`), peak-frame M-dwarf flare veto, continuous Mira/ramp/orbit-step checks, and sign-symmetric 1-frame cosmic-ray despiking.
  5. **Ashley Villar Spatial-Multivariate VRAENN + Isolation Forest (`arXiv:2010.11194` / `arXiv:2103.12102`):** Phase-conditioned bidirectional GRU Variational Autoencoder + Isolation Forest trained strictly unsupervised on 396 5-channel spatial-diagnostic windows from 144 Dev-Bench negative/nuisance cubes (`benchmark/vraenn_v16_dev_unsupervised.pt`; zero transient labels, zero Lockbox cubes).

---

## 2. Sealed Lockbox-Bench Verification Summary (Zero Post-Lockbox Tuning)

Evaluated once on the completely unseen 40% holdout split (`192` trials: `10` blind real Fausnaugh+2023 TESS SNe, `56` injected Villar+2017 KNe across `18.0–20.8 mag`, `42` injected diverse SNe/FBOTs/SBOs across `18.0–20.5 mag`, and `84` hard negatives across quiet galaxies, inverted-flux controls, displaced-sky twins, passing asteroids, and M-dwarf flares):

| Detector | Lockbox `@th2%` | Lockbox `@th1%` | KN `m50@2%` | SN `m50@2%` | Blind Real SNe | AstRej | FlareRej | InvFAR | Pos/Inv |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_baseline` (median+3×3 boxcar) | 634.72 | 672.87 | 0.00 mag | 0.00 mag | 0.0% (0/10) | 100.0% | 100.0% | 0.00% | 0.0× |
| `v16_clean_dual_glrt` (`v16.3`) | **4.95** | **5.88** | **17.29 mag** | **17.01 mag** | 10.0% (1/10) | 92.9% | **100.0%** | **0.00%** | 370.4× |
| **`v17_villar_vraenn_glrt` (`v17.0`, FROZEN)** | **4.95** | **5.88** | **17.29 mag** | **17.01 mag** | **20.0% (2/10)** | 92.9% | **100.0%** | **0.00%** | **463.0×** |

---

## 3. Pre-Registered Operating Threshold & Wave 1 Sky Selection

- **Frozen Discovery Threshold:** `score >= 5.88` (exact Lockbox 1% FAR quantile `thresh_far01`), with high-confidence Tier-1 reporting also tallied at `score >= 6.50`.
- **Target Sample (Wave 1 — Under-Surveyed Southern Nearby Universe):**
  - Catalog: GLADE+ (`VII/291/gladep`, VizieR CfA mirror)
  - Declination: `dec < -30 deg` (outside ZTF footprint; Sectors 1–47 precede ATLAS-South commissioning in Jan 2022)
  - Distance: `10 Mpc <= dL <= 100 Mpc`
  - Galactic latitude: `|b| > 15 deg`
  - Brightness cut: `7.5 <= Kmag <= 13.5` (excludes saturating `K < 7.5` cores while focusing on massive host galaxies)
  - TESS Sector Footprint: mapped offline via `tess-point`, restricted to Sectors `1–47`
  - Ranking: descending `priority_score = M_* / dL^2` (top `200` galaxy-sectors scanned in Wave 1).
- **Matched Empirical Null Controls (Run on Every Scanned Galaxy-Sector):**
  1. **Inverted-Flux Control (`sign = -1`):** exact same galaxy pixels, cadence, and detector.
  2. **Displaced-Sky Twin (`+4 px` off-galaxy):** exact same `17×17` cutout, cadence, and detector.

---

## 4. Mandatory 7-Gate Survivor Vetting

Every Wave 1 survivor with `score >= 5.88` must pass all 7 independent gates before being reported as a candidate:
1. **Before / During / After 2D Difference-Image Cutout Visual Inspection** (`runs/wave1/cutouts/<id>_bda.png`) confirming a clean stationary PSF-like monopole at/near the host galaxy.
2. **Multi-Sector TESS Recurrence Check:** download other TESS sectors covering the same host galaxy to rule out recurrent CVs, AGN, or periodic stellar variables.
3. **Solar System Small-Body Check:** NASA JPL Small-Body Identification API (`sb_ident.api`, `data_second_pass`) at the exact peak epoch and sky coordinates.
4. **Known Variable Star & Foreground Star Check:** VizieR AAVSO VSX (`B/vsx/vsx`) and Gaia DR3 (`I/355/gaiadr3`, checking proper motion, parallax, RUWE, and G/BP-RP color for foreground M-dwarfs).
5. **Known Supernova & Transient Catalog Check:** Asiago Supernova Catalog (`B/sn/sncat`), Fausnaugh+2023 TESS SNe (`J/ApJ/956/108`), ALeRCE ZTF, NED/SIMBAD (with any HTTP/timeout failures logged explicitly—never counted as zero matches), and `skydex.org/llms.txt`.
6. **Literature & Short-GRB / GW Cross-Check:** OpenAlex / arXiv search on host galaxy name + coordinates, plus GWTC/Fermi/Swift coincidence check if a fast KN-like candidate survives.
7. **Null-Control Statistical Accounting:** full comparison of Target vs Inverted-Null vs Displaced-Null survivor counts across all scanned galaxy-sectors.
