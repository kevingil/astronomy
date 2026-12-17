---
id: j0148-offset
name: Oxygen northeast of J0148 field entry 5988
short_description: A concentration of glowing gas sits beside a peak of starlight.
claim: Seven MUSE blocks favor [O III] northeast of F200W entry 5988, with oxygen and Hβ supporting z ≈ 0.49958.
claim_type: candidate
kind: Offset gas peak
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 27.170682
  dec_deg: 6.019328
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Model FWHM (arcsec)
    y_label: '[O III] contrast'
    series:
    - label: NE
      points:
      - - 0.5
        - 10.02
      - - 0.7
        - 9.18
      - - 0.9
        - 8.99
    - label: SW
      points:
      - - 0.5
        - 0.6
      - - 0.7
        - 0.08
      - - 0.9
        - -0.78
summary_rows:
- label: Shown
  value: J0148 peak 8
- label: Limit
  value: Adjusted aperture. A second galaxy is unproven.
reproduce:
  command: python3 findings/code/j0148-offset/verify.py
  data_inputs: ESO 116.28RR.001, MUSE cutout IDs and hashes in cutouts.csv. HST ACS F775W and JWST NIRCam photometry.
  files:
  - path: findings/code/j0148-offset/bridge.csv
    label: bridge.csv
  - path: findings/code/j0148-offset/budget.csv
    label: budget.csv
  - path: findings/code/j0148-offset/combined.csv
    label: combined.csv
  - path: findings/code/j0148-offset/cutouts.csv
    label: cutouts.csv
  - path: findings/code/j0148-offset/manifest.csv
    label: manifest.csv
  - path: findings/code/j0148-offset/photometry.csv
    label: photometry.csv
  - path: findings/code/j0148-offset/positions.csv
    label: positions.csv
  - path: findings/code/j0148-offset/verify.py
    label: verify.py
credit:
  observed_by: ESO 116.28RR.001, MUSE cutout IDs and hashes in cutouts.csv. HST ACS F775W and JWST NIRCam photometry.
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
  - HST ACS
  - JWST NIRCam
  result: The northeast peak is 0.725″ outside the catalog box for JWST 5988. The box need not contain the full galaxy.
    The separate J0148 feature at 7382.5 Å is roughly 9.6″ away. Priority remains open.
reported_to: not yet
---

## Plain-language summary

A concentration of glowing gas sits beside a peak of starlight. Seven MUSE blocks favor [O III] northeast of F200W entry 5988, with oxygen and Hβ supporting z ≈ 0.49958.

## Methods

We compared two positions 0.86″ apart over a grid of image widths and registration shifts. The plot shows [O III] contrast for each position at zero shift. Allow 0.1–0.2″ registration uncertainty. We kept the original [O II] test in the four later blocks.

## Measured

At 5590.01 Å the grid aperture failed with a local score of 2.24. Moving 0.281″ to the early [O III] centroid raised it to 4.88. This reuses the same data. Hubble gives 44.35 nJy with 9.29 nJy local scatter in a 0.2″ aperture. The measured lines predict only 7.60 nJy under the adopted filter model.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| J0148 peak 8 | 27.170682 | 6.019328 |

## Interpretation

The northeast peak is 0.725″ outside the catalog box for JWST 5988. The box need not contain the full galaxy. The separate J0148 feature at 7382.5 Å is roughly 9.6″ away. The excess can include ordinary stellar light from the same system. Independent spectra resolving both peaks around Hα at 9844 Å would test their relative velocities.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on J0148 peak 8. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
