---
id: eso399-gas
name: A northern gas knot in ESO 399-20
short_description: Two emission lines trace the same motion near an active nucleus.
claim: Over five nights the mean velocities from Hα and [N II] 6583 agree to within 1 km/s at the northern knot.
claim_type: candidate
kind: Resolved disk kinematics
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 301.74118
  dec_deg: -34.54807
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Observation night in time order
    y_label: Velocity (km/s)
    series:
    - label: Hα
      points:
      - - 1
        - 202.8903961
      - - 2
        - 197.7254082
      - - 3
        - 205.1444519
      - - 4
        - 207.9125356
      - - 5
        - 194.1180719
    - label: '[N II]'
      points:
      - - 1
        - 190.7731877
      - - 2
        - 205.1880108
      - - 3
        - 185.7149316
      - - 4
        - 203.7138282
      - - 5
        - 221.6545099
summary_rows:
- label: Shown
  value: ESO 399-20 northern knot
- label: Limit
  value: Disk rotation remains a sufficient explanation.
reproduce:
  command: python3 findings/code/eso399-gas/verify.py
  data_inputs: ESO VLT/MUSE narrow-field observations on 26 April and 3, 4, 22 and 25 May 2025. Raw filenames and
    product URLs in central-early.csv and central-later.csv.
  files:
  - path: findings/code/eso399-gas/central-early.csv
    label: central-early.csv
  - path: findings/code/eso399-gas/central-later.csv
    label: central-later.csv
  - path: findings/code/eso399-gas/central-tests.csv
    label: central-tests.csv
  - path: findings/code/eso399-gas/manifest.csv
    label: manifest.csv
  - path: findings/code/eso399-gas/north-fits.csv
    label: north-fits.csv
  - path: findings/code/eso399-gas/positions.csv
    label: positions.csv
  - path: findings/code/eso399-gas/velocity.csv
    label: velocity.csv
  - path: findings/code/eso399-gas/verify.py
    label: verify.py
credit:
  observed_by: ESO VLT/MUSE narrow-field observations on 26 April and 3, 4, 22 and 25 May 2025. Raw filenames and
    product URLs in central-early.csv and central-later.csv.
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
  - HST
  - INSPIRE
  - arXiv
  result: The Seyfert nucleus [MCG-06-44-017](https://simbad.cds.unistra.fr/simbad/sim-id?Ident=MCG-06-44-017) is
    about 1.7″ away. The nearest Gaia DR3 entry is 1.69″ away. VizieR radio and X-ray positions are ambiguous here.
    Searches by host alias did not settle prior resolved velocity coverage. Priority remains open.
reported_to: not yet
---

## Plain-language summary

Two emission lines trace the same motion near an active nucleus. Over five nights the mean velocities from Hα and [N II] 6583 agree to within 1 km/s at the northern knot.

## Methods

We compared the first three nights with two later dates and fit the lines in 0.12″ apertures. Three of four central features repeated. A separate wider search repeated zero of eight positive trials and two of thirteen reversed controls. We compared the knot with surrounding disk velocities.

## Measured

Hα gives z = 0.025840 with night-to-night scatter 0.000019. [N II] gives 0.025839 with scatter 0.000048. Both put the gas about +201 km/s relative to z = 0.0251503. These scatters exclude calibration error. The weaker 6548 fits are unstable. The surrounding disk reaches median velocities of +171 and +160 km/s in the two wider maps.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| ESO 399-20 northern knot | 301.74118 | -34.54807 |

## Interpretation

The Seyfert nucleus [MCG-06-44-017](https://simbad.cds.unistra.fr/simbad/sim-id?Ident=MCG-06-44-017) is about 1.7″ away. The nearest Gaia DR3 entry is 1.69″ away. VizieR radio and X-ray positions are ambiguous here. Searches by host alias did not settle prior resolved velocity coverage. The sharpest later exposure permits a point source. Hubble imaging suffers from dust and bright host light. A resolved stellar velocity map at the knot could test whether it follows disk rotation.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on ESO 399-20 northern knot. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
