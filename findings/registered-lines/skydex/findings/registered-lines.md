---
id: registered-lines
name: Five recurring lines in four MUSE fields
short_description: Small pointing shifts can hide a narrow feature when spectra are combined.
claim: After independent field registration, five features at four selected positions repeat across both observation
  splits.
claim_type: candidate
kind: Unidentified spectral features
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords:
  ra_deg: 150.087085
  dec_deg: 2.30592
identifiers: []
viewer: data-plot
viewer_data:
  plot:
    mode: scatter
    x_label: Usable block
    y_label: Registered local contrast
    series:
    - label: E0489 at 5100 Å
      points:
      - - 1
        - 4.232
      - - 2
        - 6.255
      - - 3
        - 5.546
summary_rows:
- label: Shown
  value: E0489
- label: Limit
  value: Exploratory alignment. No secure line identities.
reproduce:
  command: python3 findings/code/registered-lines/verify.py
  data_inputs: ESO MUSE, 27 products tested including five with no usable target pixels. Product IDs, cutout URLs
    and hashes in registered_coverage.csv.
  files:
  - path: findings/code/registered-lines/alignment.csv
    label: alignment.csv
  - path: findings/code/registered-lines/cutouts.csv
    label: cutouts.csv
  - path: findings/code/registered-lines/g141.csv
    label: g141.csv
  - path: findings/code/registered-lines/grism-test.csv
    label: grism-test.csv
  - path: findings/code/registered-lines/line_tests.csv
    label: line_tests.csv
  - path: findings/code/registered-lines/manifest.csv
    label: manifest.csv
  - path: findings/code/registered-lines/models.csv
    label: models.csv
  - path: findings/code/registered-lines/positions.csv
    label: positions.csv
  - path: findings/code/registered-lines/registered_coverage.csv
    label: registered_coverage.csv
  - path: findings/code/registered-lines/registered_line_tests.csv
    label: registered_line_tests.csv
  - path: findings/code/registered-lines/sky.csv
    label: sky.csv
  - path: findings/code/registered-lines/verify.py
    label: verify.py
credit:
  observed_by: ESO MUSE, 27 products tested including five with no usable target pixels. Product IDs, cutout URLs
    and hashes in registered_coverage.csv.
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
  - HST G141
  - MAST
  - Legacy DR11
  result: The ten published SkyDex proximity flags for E0489 concern moving targets at least 539″ away. No repeatable
    HST G141 pattern confirms a line identification. Five downloads changed hashes but matched pixel for pixel on
    48 shared line planes apiece. Priority remains open.
reported_to: not yet
batch_count: 4
---

## Plain-language summary

Small pointing shifts can hide a narrow feature when spectra are combined. After independent field registration, five features at four selected positions repeat across both observation splits.

## Methods

After inspecting the original extractions, we aligned the continuum outside 5″ against Legacy DR11. All 22 usable products had split disagreements below 0.4″. We used a 0.45″ aperture, 1–1.6″ background and ±3.125 Å line window. The local threshold was above 5 combined and above 2 in each half.

## Measured

Combined contrasts before and after registration are shown below. None of the six original measurements passed. These are follow-up tests on the same data. The plot shows the three usable E0489 blocks. Three other E0489 footprints missed the source.

| Site | Å | Original | Aligned |
|---|---:|---:|---:|
| E0489 | 5100.23 | −0.655 | 9.032 |
| J0148 | 7382.5 | 4.24 | 11.16 |
| Nancy H | 4863 | −0.755 | 9.515 |
| Nancy H | 8226 | −1.32 | 10.43 |
| J0100 SW | 7421 | 4.57 | 20.71 |
| E0525 B, failed trial | 5274 | 3.38 | 3.59 |

| Reference | RA (°) | Dec (°) |
|---|---:|---:|
| E0489 | 150.087085 | 2.30592 |
| J0148 7382.5 Å | 27.170135 | 6.01673 |
| H in SN Nancy field | 209.599807 | -3.045109 |
| J0100 southwest 7421 Å | 15.02924347 | 28.05763985 |

## Interpretation

The ten published SkyDex proximity flags for E0489 concern moving targets at least 539″ away. No repeatable HST G141 pattern confirms a line identification. Five downloads changed hashes but matched pixel for pixel on 48 shared line planes apiece. At J0148 the 5578 Å window overlaps atmospheric emission. Nearby apertures match or exceed it in six of seven blocks, and the predicted stronger oxygen line scores 0.56. This site is distinct from peak 8. The nearest NED entries in J0148 and J0100 are 10.43″ and 4.82″ away. Only two of six Nancy image splits favor two components. At J0100 an asymmetric profile competes with a doublet and neither nearby continuum peak supplies a redshift. The Webb grism test lacks a consistent pattern. Independent companion lines are needed at each position.

## Reproduction

Coordinates are ICRS extraction references. The viewer centers on E0489. Run the attached Python check to reproduce the numerical comparisons from derived tables. It does not reduce the raw observations. The position table uses 10.8″ SIMBAD and NED cones and 10″ VizieR Gaia DR3 cones. Blank separations indicate no match in the cone. SIMBAD results came from IDIA after automated lookups failed. Nearby catalog redshifts apply only to their listed sources.
