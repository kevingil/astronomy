---
id: spt-plume
name: A southern gas plume in SPT J0411
short_description: Gas farther south of a bright galaxy moves progressively toward us relative to gas near its center.
claim: Between 3″ and 11″ along one plume the fitted [O II] velocity falls by about 178 and 212 km/s in two independent
  block pairs.
claim_type: candidate
kind: Resolved ionized gas
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 62.813832
  dec_deg: -48.310491
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Projected offset (arcsec)
    y_label: '[O II] velocity (km/s)'
    series:
    - label: first
      points:
      - - 3.0
        - -15.3468471
      - - 5.0
        - -54.8589999
      - - 7.0
        - -114.6493754
      - - 9.0
        - -160.0290762
      - - 11.0
        - -192.9852434
    - label: later
      points:
      - - 3.0
        - -9.5943779
      - - 5.0
        - -52.1985324
      - - 7.0
        - -116.3064467
      - - 9.0
        - -182.9642405
      - - 11.0
        - -221.8568574
summary_rows:
- label: Shown
  value: SPT J0411 northeast southern plume
- label: Limit
  value: One structure. Origin and ownership uncertain.
reproduce:
  command: python3 findings/code/spt-plume/verify.py
  data_inputs: ESO VLT/MUSE, SPT-CL J0411−4819, blocks 4468235, 4468238, 4468241 and 4468244. Two exposures per block,
    25–31 October 2025.
  files:
  - path: findings/code/spt-plume/discover.csv
    label: discover.csv
  - path: findings/code/spt-plume/manifest.csv
    label: manifest.csv
  - path: findings/code/spt-plume/masked.csv
    label: masked.csv
  - path: findings/code/spt-plume/positions.csv
    label: positions.csv
  - path: findings/code/spt-plume/profiles.csv
    label: profiles.csv
  - path: findings/code/spt-plume/robust.csv
    label: robust.csv
  - path: findings/code/spt-plume/validate.csv
    label: validate.csv
  - path: findings/code/spt-plume/verify.py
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
  - Legacy DR11
  - Euclid VIS
  result: The reference center is WISEA J041115.33−481837.8. The other coordinate marks the earlier search around
    trials 14 and 236. Both point to this investigation. Priority remains open.
reported_to: not yet
---

## Plain-language summary

Gas farther south of a bright galaxy moves progressively toward us relative to gas near its center. Between 3″ and 11″ along one plume the fitted [O II] velocity falls by about 178 and 212 km/s in two independent block pairs.

## Methods

In each pair we removed local continuum and the median across 24 directions at the same radius. Both oxygen lines share width and velocity. The ratio was allowed to range from 0.35 to 1.55. We repeated the comparison masking compact VIS peaks at 0.75″ and 1.1″.

## Measured

Relative to z = 0.431, the 3″ and 11″ velocities were −15 and −193 km/s at first and −10 and −222 km/s later. Several doublet fits reach a ratio bound. The shift still exceeds 110 km/s when the ratio and direction are varied. With either mask, [O II] and Hβ rank first in both the 3–7″ and 7–11″ intervals. Outer Hγ fails in both halves.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| SPT northeast 14 and 236 | 62.814444 | -48.311696 |
| SPT J0411 northeast southern plume | 62.813832 | -48.310491 |

## Interpretation

The reference center is WISEA J041115.33−481837.8. The other coordinate marks the earlier search around trials 14 and 236. Both point to this investigation. The direction and velocities were selected on these spectra, so ranks are descriptive. The 13″ bin includes an additional galaxy. Deeper stellar absorption measurements along the plume could test whether the gas shares a stellar component. Stripping is one possible origin.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on SPT J0411 northeast southern plume. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
