---
id: spt-gas
name: Three gas redshifts in SPT J0411
short_description: Light from several galaxies overlaps along this line of sight.
claim: Four MUSE blocks trace gas at z ≈ 0.40974, 0.32047 and 0.41259 at SPT 226, 242 and 84 respectively.
claim_type: candidate
kind: Nebular spectroscopy
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 62.814358
  dec_deg: -48.317349
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: MUSE block index
    y_label: '[O III] redshift'
    series:
    - label: '226'
      points:
      - - 0.0
        - 0.4097568
      - - 1.0
        - 0.4097429
      - - 2.0
        - 0.4097564
      - - 3.0
        - 0.4097527
    - label: '224'
      points:
      - - 0.0
        - 0.4089596
      - - 1.0
        - 0.4089654
      - - 2.0
        - 0.4089647
      - - 3.0
        - 0.4089694
summary_rows:
- label: Shown
  value: SPT 226
- label: Limit
  value: Gas redshifts only. Host assignments remain uncertain.
reproduce:
  command: python3 findings/code/spt-gas/verify.py
  data_inputs: ESO VLT/MUSE, SPT-CL J0411−4819, blocks 4468235, 4468238, 4468241 and 4468244. Two exposures per block,
    25–31 October 2025.
  files:
  - path: findings/code/spt-gas/coverage.csv
    label: coverage.csv
  - path: findings/code/spt-gas/discover.csv
    label: discover.csv
  - path: findings/code/spt-gas/exchange.csv
    label: exchange.csv
  - path: findings/code/spt-gas/line-fits.csv
    label: line-fits.csv
  - path: findings/code/spt-gas/manifest.csv
    label: manifest.csv
  - path: findings/code/spt-gas/models.csv
    label: models.csv
  - path: findings/code/spt-gas/ne-knots.csv
    label: ne-knots.csv
  - path: findings/code/spt-gas/positions.csv
    label: positions.csv
  - path: findings/code/spt-gas/validate.csv
    label: validate.csv
  - path: findings/code/spt-gas/verify.py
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
  - Euclid Q1 and DR1
  - SPT-GMOS
  - GALEX
  result: Euclid Q1 detected 242 and 84 as 3648 and 3659. The nearest [SPT-GMOS](https://arxiv.org/abs/1609.05211)
    positions in the field table lie about 14.0″, 6.8″ and 4.5″ from 226, 242 and 84. These entries cannot supply
    the knot redshifts. Priority remains open.
reported_to: not yet
batch_count: 3
---

## Plain-language summary

Light from several galaxies overlaps along this line of sight. Four MUSE blocks trace gas at z ≈ 0.40974, 0.32047 and 0.41259 at SPT 226, 242 and 84 respectively.

## Methods

We compared oxygen and Balmer fits in two early and two later blocks. For 226 we trained velocity profiles on each half and tested on the other. For 242 (initial trial 17) we compared fits centered on either optical peak with shifts up to 0.12″.

## Measured

At 226, [O III] 5007 sits about 165 km/s above trial 224. The plot compares the two peaks. A smooth change predicts the intervening spectra better than a fixed pair in the full interval (loss 4.95 versus 31.21 and 7.03 versus 22.30). GALEXASC J041115.54−481902.2 lies about 0.98″ away on this crowded sightline.

At 242, five lines in each half favor the fainter peak. The brighter neighbor 0.804″ away has stellar z ≈ 0.4240. At 84 the mean [O III] 5007 redshift is 0.41260 and the hydrogen lines support the assignment. The difference in the last digit reflects the choice of lines.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| SPT 226 | 62.814358 | -48.317349 |
| SPT 242 | 62.803176 | -48.316786 |
| SPT 84 | 62.804145 | -48.317131 |

## Interpretation

Euclid Q1 detected 242 and 84 as 3648 and 3659. The nearest [SPT-GMOS](https://arxiv.org/abs/1609.05211) positions in the field table lie about 14.0″, 6.8″ and 4.5″ from 226, 242 and 84. These entries cannot supply the knot redshifts. DR1 also contains light at 84. The measurements do not establish a second galaxy at 226. Higher resolution spectra across the spiral arm could separate blended velocities.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on SPT 226. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
