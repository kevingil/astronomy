---
id: spt-lines
name: Three single-line peaks in SPT J0411
short_description: Two sky positions have nearly the same color, and a third peak is slightly redder.
claim: SPT 379 repeats near 7059 Å while 318 and 186 show localized emission at 7025.12 and 7025.22 Å.
claim_type: candidate
kind: Unidentified emission lines
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 62.8170103
  dec_deg: -48.3168455
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: MUSE block
    y_label: Native strength at 379
    series:
    - label: SPT 379
      points:
      - - 0.0
        - 3.25
      - - 1.0
        - 2.373
      - - 2.0
        - 2.391
      - - 3.0
        - 2.793
summary_rows:
- label: Shown
  value: SPT 379
- label: Limit
  value: No secure identification or lens association.
reproduce:
  command: python3 findings/code/spt-lines/verify.py
  data_inputs: ESO VLT/MUSE, SPT-CL J0411−4819, blocks 4468235, 4468238, 4468241 and 4468244. Two exposures per block,
    25–31 October 2025.
  files:
  - path: findings/code/spt-lines/discover.csv
    label: discover.csv
  - path: findings/code/spt-lines/free.csv
    label: free.csv
  - path: findings/code/spt-lines/manifest.csv
    label: manifest.csv
  - path: findings/code/spt-lines/native.csv
    label: native.csv
  - path: findings/code/spt-lines/positions.csv
    label: positions.csv
  - path: findings/code/spt-lines/q318-field.csv
    label: q318-field.csv
  - path: findings/code/spt-lines/q318-fit.csv
    label: q318-fit.csv
  - path: findings/code/spt-lines/q318-other.csv
    label: q318-other.csv
  - path: findings/code/spt-lines/supports.csv
    label: supports.csv
  - path: findings/code/spt-lines/validate.csv
    label: validate.csv
  - path: findings/code/spt-lines/verify.py
    label: verify.py
credit:
  observed_by: ESO VLT/MUSE, SPT-CL J0411−4819, blocks 4468235, 4468238, 4468241 and 4468244. Two exposures per block,
    25–31 October 2025.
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
  - Euclid Q1
  result: Trial 379 recovers earlier trial 225 within 0.09″ in the same data. A flagged Euclid Q1 entry lies 0.72″
    from 318. Priority remains open.
reported_to: not yet
batch_count: 3
---

## Plain-language summary

Two sky positions have nearly the same color, and a third peak is slightly redder. SPT 379 repeats near 7059 Å while 318 and 186 show localized emission at 7025.12 and 7025.22 Å.

## Methods

The signed search gave 183 repeats among 211 positive peaks and 207 among 242 sign-reversed peaks. Recurrence is common. We compared the first two blocks to the last two, then inspected local controls and possible companion lines using the same cubes.

## Measured

The 379 fits give 7059.42 and 7059.32 Å in air. Only one of three supporting transitions passed. The plot shows native block strengths.

For 318 and 186, 11.71″ apart, the line exceeds all 1,502 same-channel apertures in each half. Trial 318 used an adjusted centroid and one individual width hits its bound. Neither peak reaches the required combined contrast of 5 in any of 13 companion tests. The best is 2.38.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| SPT 379 | 62.8170103 | -48.3168455 |
| SPT 318 | 62.82184252 | -48.31197868 |
| SPT 186 | 62.81711692 | -48.31114021 |

## Interpretation

Trial 379 recovers earlier trial 225 within 0.09″ in the same data. A flagged Euclid Q1 entry lies 0.72″ from 318. The control ranks are exploratory. The 7059 Å line lies near the wavelength of gas at 226, about 6.6″ away. Independent spectra must establish companion lines before inferring any common source or distance.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on SPT 379. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
