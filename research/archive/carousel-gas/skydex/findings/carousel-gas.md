---
id: carousel-gas
name: A foreground knot beside the Carousel arc
short_description: The faint patch beside the arc has a spectrum quite different from the distant arc.
claim: MUSE detects both [O III] lines and Hβ at z ≈ 0.49562 near Carousel Lens member 2667.
claim_type: candidate
kind: Nebular line measurement
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 90.9899
  dec_deg: -35.97093
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: MUSE block index
    y_label: Fitted redshift
    series:
    - label: '5007'
      points:
      - - 0.0
        - 0.4956438
      - - 1.0
        - 0.4956164
      - - 2.0
        - 0.4956082
      - - 3.0
        - 0.4956155
    - label: '4959'
      points:
      - - 0.0
        - 0.495595
      - - 1.0
        - 0.4956949
      - - 2.0
        - 0.495637
      - - 3.0
        - 0.495585
    - label: Hβ
      points:
      - - 0.0
        - 0.4956681
      - - 1.0
        - 0.4957281
      - - 2.0
        - 0.4954232
      - - 3.0
        - 0.4955104
summary_rows:
- label: Shown
  value: Carousel Lens optical 2
- label: Limit
  value: Projection does not establish cluster membership.
reproduce:
  command: python3 findings/code/carousel-gas/verify.py
  data_inputs: ESO 114.27K4.001, four MUSE blocks in December 2024 and January 2025. Older products in rep-data.csv.
  files:
  - path: findings/code/carousel-gas/fits.csv
    label: fits.csv
  - path: findings/code/carousel-gas/manifest.csv
    label: manifest.csv
  - path: findings/code/carousel-gas/muse.csv
    label: muse.csv
  - path: findings/code/carousel-gas/positions.csv
    label: positions.csv
  - path: findings/code/carousel-gas/rep-data.csv
    label: rep-data.csv
  - path: findings/code/carousel-gas/replication.csv
    label: replication.csv
  - path: findings/code/carousel-gas/verify.py
    label: verify.py
credit:
  observed_by: ESO 114.27K4.001, four MUSE blocks in December 2024 and January 2025. Older products in rep-data.csv.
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
  - Carousel Lens I
  - Euclid
  - HST
  result: The [background arc](https://arxiv.org/abs/2408.10320) is source 5 at z ≈ 1.432. The [Carousel Lens survey](https://arxiv.org/abs/2601.14422)
    identifies member 2667. The gas lies 2.84″ from its center, projected near a known background arc. Priority remains
    open.
reported_to: not yet
---

## Plain-language summary

The faint patch beside the arc has a spectrum quite different from the distant arc. MUSE detects both [O III] lines and Hβ at z ≈ 0.49562 near Carousel Lens member 2667.

## Methods

We measured optical trial 2 in a 0.8″ aperture on 8 December and tested the fixed channels on 1 January. Across overlapping searches, 20 positive and 27 negative repeats occurred among 90 signed predictions. We separately tested two older dates and excluded a deep reduction that reused exposures.

## Measured

The 5007, 4959 and Hβ fits give mean redshifts of 0.495621, 0.495628 and 0.495582. The four 5007 fits scatter by 0.000016 before calibration errors. In September 2022 the three local scores are 2.60, 2.62 and −0.06. In September 2023 they are 11.58, 3.77 and −0.22. Both older Hβ tests fail.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| Carousel Lens optical 2 | 90.9899 | -35.97093 |

## Interpretation

The [background arc](https://arxiv.org/abs/2408.10320) is source 5 at z ≈ 1.432. The [Carousel Lens survey](https://arxiv.org/abs/2601.14422) identifies member 2667. The gas lies 2.84″ from its center, projected near a known background arc. Hubble and Euclid show a faint knot. Its gas widths are consistent with a field star observed in the same blocks. Spectroscopy of the stellar continuum could test whether the knot belongs to the nearby galaxy.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on Carousel Lens optical 2. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
