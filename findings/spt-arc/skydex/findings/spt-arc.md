---
id: spt-arc
name: Carbon lines on the SPT J0411 arc
short_description: An arc marked by earlier lens inspectors has a patch of gas just off the brightest light.
claim: Repeated C III] and supporting O III] emission favor z ≈ 2.6627 at SPT 95.
claim_type: candidate
kind: Candidate ultraviolet line redshift
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 62.819737
  dec_deg: -48.315922
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: MUSE block
    y_label: Doublet contrast
    series:
    - label: gas
      points:
      - - 0.0
        - 4.4666816
      - - 1.0
        - 3.9299905
      - - 2.0
        - 2.8385392
      - - 3.0
        - 7.1442838
    - label: bright
      points:
      - - 0.0
        - -0.5937741
      - - 1.0
        - -0.0950452
      - - 2.0
        - -0.221704
      - - 3.0
        - -0.77381
summary_rows:
- label: Shown
  value: SPT 95
- label: Limit
  value: Component identity and lens geometry remain open.
reproduce:
  command: python3 findings/code/spt-arc/verify.py
  data_inputs: ESO VLT/MUSE, SPT-CL J0411−4819, blocks 4468235, 4468238, 4468241 and 4468244. Two exposures per block,
    25–31 October 2025.
  files:
  - path: findings/code/spt-arc/compare.csv
    label: compare.csv
  - path: findings/code/spt-arc/controls.csv
    label: controls.csv
  - path: findings/code/spt-arc/discover.csv
    label: discover.csv
  - path: findings/code/spt-arc/gas.csv
    label: gas.csv
  - path: findings/code/spt-arc/manifest.csv
    label: manifest.csv
  - path: findings/code/spt-arc/position.csv
    label: position.csv
  - path: findings/code/spt-arc/positions.csv
    label: positions.csv
  - path: findings/code/spt-arc/validate.csv
    label: validate.csv
  - path: findings/code/spt-arc/verify.py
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
  - SPT-GMOS
  result: '[Euclid Q1 XXXIII, Figure 8a](https://arxiv.org/pdf/2503.15330#page=10) highlights this region as ACT-CLJ0411.2−4819.
    The closest [SPT-GMOS](https://arxiv.org/abs/1609.05211) entry is 2.21″ away at z = 0.431066. Neither establishes
    a redshift for this gas. Priority remains open.'
reported_to: not yet
---

## Plain-language summary

An arc marked by earlier lens inspectors has a patch of gas just off the brightest light. Repeated C III] and supporting O III] emission favor z ≈ 2.6627 at SPT 95.

## Methods

We tested the first two MUSE blocks against two more on 31 October. After inspecting maps we shifted the aperture 0.05″ west and 0.27″ south. A simultaneous fit compared the gas position and a continuum peak 0.39″ away.

## Measured

The stronger carbon component lies near 6981.7 Å in air. The four summed doublet contrasts are 4.47, 3.93, 2.84 and 7.14 at the gas position. All four are negative at the bright neighbor in this fit. The two amplitudes are anticorrelated. O III] 1666 reaches local spectral contrasts of 4.24 and 2.57 in the two halves. C IV depends on the controls.

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| SPT 95 | 62.819737 | -48.315922 |

## Interpretation

[Euclid Q1 XXXIII, Figure 8a](https://arxiv.org/pdf/2503.15330#page=10) highlights this region as ACT-CLJ0411.2−4819. The closest [SPT-GMOS](https://arxiv.org/abs/1609.05211) entry is 2.21″ away at z = 0.431066. Neither establishes a redshift for this gas. The 5577.5 Å sky residual has a different spatial distribution. The weaker extension 2″ northwest was selected after inspection. A resolved near-infrared spectrum could distinguish the components and test the tentative redshift.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on SPT 95. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
