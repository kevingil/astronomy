# Pre-Registered Wave 2 Archival Search Protocol (`kilonovae-in-tess`)

- **Hunt:** Skydex `kilonovae-in-tess` (*"Kilonovae hiding in TESS"*, requested by Ashley Villar)
- **Frozen Date (UTC):** 2026-12-18
- **Status:** Frozen prior to scanning any Wave 2 galaxy-sectors (`rows 200–499` of `runs/wave1/wave1_targets.csv`).

---

## 1. Frozen Wave 2 Detector (`v18_compstar_vraenn_glrt`, `v18.0`)

Extends the Lockbox-verified `v17_villar_vraenn_glrt` architecture with two pre-registered false-alarm vetoes motivated directly by Wave 1 visual & comparison-star forensics:
1. **Automated Comparison-Star Thermal Focus / Breathing Veto (`compstar_focus`):** Measures the identical temporal matched-filter fractional change `ΔF / F_static` across up to 5 bright isolated off-target field stars (`r ≥ 3.5 px`, `F_3x3 ≥ 100 e⁻/s`). Vetoes camera-wide thermal focus ramps (e.g. Sector 35 Cam2 CCD3 / Sector 8 safe mode) when `≥ 2` comparison stars move in the same direction with median `ΔF/F ≥ 35%` of the target's fractional change (`median z > 2.5`).
2. **Expanded 9×9 Off-Galaxy Bright-Variable Bleed Veto (`neighbor_bleed`):** Vetoes PSF wing leakage from bright variable stars located `2.2–4.6 px` off-galaxy (e.g. `W1_G1261250`).

**Dev-Bench Validation (328 trials, zero Lockbox touching):**
- `@th2% = 5.75`, **`@th1% = 5.95`** (all-time low; down from `6.60 / 7.44` in `v17` and `502.03` in `v0_baseline`).
- `InvFAR = 0.00%`, `AstRej = 95.83%`, `FlareRej = 95.83%`, `Pos/Inv = 597.8×`, `Real SNe (≤18.5) = 56.25% (9/16)`.

---

## 2. Wave 2 Sample, Frozen Threshold & Null Controls

- **Frozen Discovery Threshold:** `score >= 5.95` (exact Dev-Bench 1% FAR quantile `thresh_far01`, also strictly above Lockbox `5.88`).
- **Wave 2 Sky Selection:** Rows `200–499` (**300 new pre-ATLAS-South southern massive galaxy-sectors**, disjoint from Wave 1 rows `0–199`) from `runs/wave1/wave1_targets.csv` (`δ < -30°`, `10 ≤ dL ≤ 100 Mpc`, `|b| > 15°`, `7.5 ≤ K ≤ 13.5`, TESS Sectors `1–47`, ranked by `M_* / dL^2`; bringing combined Wave 1 + Wave 2 coverage to **500 galaxy-sectors / ~37.5 galaxy-years**).
- **Matched Null Controls:** Inverted-flux (`sign = -1`) and displaced-sky (`+4 px`) twins run on every Wave 2 cube, plus cross-wave multi-sector recurrence checks across all Wave 1 + Wave 2 sectors.
- **7-Gate Vetting:** Identical to `PROTOCOL.md` (BDA cutouts, multi-sector recurrence, JPL small bodies, VSX + Gaia DR3, Asiago/Fausnaugh/ALeRCE/Skydex/OpenAlex, comparison-star forensics, and empirical null accounting).
