---
id: act-wide
name: Two emission peaks in the ACT J0414 lens field
short_description: One peak splits into two colors, while a second lies close to a bright oxygen source.
claim: MUSE recovers a doublet near 8001 Å at ACT 192 and a separate 8566 Å feature at ACT 4 on both nights.
claim_type: candidate
kind: Optical line candidates
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 63.5537346
  dec_deg: -46.2073575
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Night (1 = Nov 16, 2 = Nov 24)
    y_label: ACT 192 separation (Å)
    series:
    - label: Local plane
      points:
      - - 1
        - 5.9806887
      - - 2
        - 5.6680363
    - label: Raw
      points:
      - - 1
        - 5.573052
      - - 2
        - 5.8413777
summary_rows:
- label: Shown
  value: ACT 192
- label: Limit
  value: Only the doublet has a preferred redshift.
reproduce:
  command: python3 findings/code/act-wide/verify.py
  data_inputs: ESO MUSE 116.28YT.001, 16 and 24 November 2025. Five products from four blocks listed in the input
    tables.
  files:
  - path: findings/code/act-wide/early-input.csv
    label: early-input.csv
  - path: findings/code/act-wide/late-input.csv
    label: late-input.csv
  - path: findings/code/act-wide/late.csv
    label: late.csv
  - path: findings/code/act-wide/lines.csv
    label: lines.csv
  - path: findings/code/act-wide/manifest.csv
    label: manifest.csv
  - path: findings/code/act-wide/positions.csv
    label: positions.csv
  - path: findings/code/act-wide/split.csv
    label: split.csv
  - path: findings/code/act-wide/subtracted.csv
    label: subtracted.csv
  - path: findings/code/act-wide/verify.py
    label: verify.py
credit:
  observed_by: ESO MUSE 116.28YT.001, 16 and 24 November 2025. Five products from four blocks listed in the input
    tables.
  measured_by: Kevin (@kevingil), with OpenAI Codex
  found_by: Kevin (@kevingil), with OpenAI Codex
data:
  survey: ESO VLT/MUSE
  release: Public archival data through 17 December 2026
  usage_rules: Based on observations collected at the European Southern Observatory. Cite ESO and the observing teams
    using the listed blocks and products.
known_check:
  date: '2026-12-17'
  sources:
  - SkyDex
  - SIMBAD
  - NED
  - VizieR Gaia DR3
  - Euclid Q1 and DR1
  result: Euclid Q1 and DR1 show nearby light. WISEA J041411.95−461230.3 at z ≈ 0.190 lies 1.50″ from ACT 4. ACT 192
    is wide trial 17. ACT 4 is 8.07″ from our separate ACT 200 measurement at 63.547706°, −46.207190°. Priority remains
    open.
reported_to: not yet
batch_count: 2
---

## Plain-language summary

One peak splits into two colors, while a second lies close to a bright oxygen source. MUSE recovers a doublet near 8001 Å at ACT 192 and a separate 8566 Å feature at ACT 4 on both nights.

## Methods

We fixed first-night peaks before measuring the second night. The 29 signed trials include previously inspected locations. Two later products share a block. We compared Gaussian profiles after local background removal and repeated the fits with the original continuum.

## Measured

At 192 the free separation is 5.72 ± 0.57 Å (fit error only). The [O II] model predicts 5.97 Å at z ≈ 1.14654. Its residuals are smaller on each night than for C III], C IV, Mg II or a single line. Euclid VIS widths are about 0.41″ × 0.28″ and 0.45″ × 0.26″ in two visit groups. The plot shows the fitted doublet separation by night.

At 4 the map contrasts are 4.61 and 7.93. With surrounding spectra scaled to the local continuum they become 3.50 and 6.57. The putative 8484 Å companion reaches only 2.63 combined under that subtraction and its later spatial fit hits a bound.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| ACT 192 | 63.5537346 | -46.2073575 |
| ACT 4 | 63.549936 | -46.208847 |

## Interpretation

Euclid Q1 and DR1 show nearby light. WISEA J041411.95−461230.3 at z ≈ 0.190 lies 1.50″ from ACT 4. ACT 192 is wide trial 17. ACT 4 is 8.07″ from our separate ACT 200 measurement at 63.547706°, −46.207190°. Neither the apparent elongation nor the wavelength coincidence establishes lensing. Independent infrared lines could test the conditional redshift at 192. A deeper resolved spectrum should test the weak companion at 4.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on ACT 192. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
