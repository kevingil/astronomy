---
id: muse-spt0411-inner
name: "SPT J0411 · two oxygen peaks at z ≈ 0.922"
short_description: "MUSE spectra reveal gas at the same redshift in two regions behind a known cluster lens."
claim: "Four MUSE nights place two gas peaks 6.53″ apart at z ≈ 0.9219 in SPT-CL J0411−4819. The northwest peak lies near a previously flagged spiral. Whether the southeast peak repeats part of that source remains open."
claim_type: candidate
kind: "Spatially resolved gas redshift and candidate association"
uat: [1558, 584, 670]
moving: false
discoverer: "Kevin (@kevingil)"
discovered_date: "2026-12-16"
coords: {ra_deg: 62.796127, dec_deg: -48.327938}
identifiers: []
viewer: figure
images:
  cutout: findings/assets/muse-spt0411-inner/field.webp
  cutout_label: "VLT/MUSE · [O II] in cyan, nearby continuum in amber · N up, E left"
  fov_arcsec: 22
  scale_label: "22″ field"
  figure: findings/assets/muse-spt0411-inner/spectra.webp
  figure_caption: "Fixed apertures A and B. The oxygen lines are separated by about 5.35 Å. Hydrogen falls near the red edge of the instrument. Each profile is normalized independently."
summary_rows:
  - {label: "Gas redshift", value: "≈ 0.9219"}
  - {label: "Lookback time", value: "7.61 Gyr", dim: "Planck18"}
  - {label: "Aperture separation", value: "6.53″"}
  - {label: "Foreground cluster", value: "z ≈ 0.424"}
  - {label: "Published outer arc", value: "z ≈ 1.771"}
reproduce:
  command: "python3 findings/code/muse-spt0411-inner/verify.py"
  data_inputs: "ESO VLT/MUSE programme 116.28YT.001, blocks 4468252, 4468255, 4468258 and 4468249. Science hashes and raw exposure names in inputs.csv."
  files:
    - {path: findings/code/muse-spt0411-inner/alignment.csv, label: "alignment.csv"}
    - {path: findings/code/muse-spt0411-inner/archive.py, label: "archive.py"}
    - {path: findings/code/muse-spt0411-inner/continuum.csv, label: "continuum.csv"}
    - {path: findings/code/muse-spt0411-inner/controls.csv, label: "controls.csv"}
    - {path: findings/code/muse-spt0411-inner/coordinates.csv, label: "coordinates.csv"}
    - {path: findings/code/muse-spt0411-inner/counter.csv, label: "counter.csv"}
    - {path: findings/code/muse-spt0411-inner/discovery.csv, label: "discovery.csv"}
    - {path: findings/code/muse-spt0411-inner/figure.py, label: "figure.py"}
    - {path: findings/code/muse-spt0411-inner/geometry.csv, label: "geometry.csv"}
    - {path: findings/code/muse-spt0411-inner/geometry.py, label: "geometry.py"}
    - {path: findings/code/muse-spt0411-inner/inputs.csv, label: "inputs.csv"}
    - {path: findings/code/muse-spt0411-inner/lens_cases.csv, label: "lens_cases.csv"}
    - {path: findings/code/muse-spt0411-inner/lens_check.py, label: "lens_check.py"}
    - {path: findings/code/muse-spt0411-inner/methods.txt, label: "Methods, selection and model limitations"}
    - {path: findings/code/muse-spt0411-inner/measure.py, label: "measure.py"}
    - {path: findings/code/muse-spt0411-inner/oxygen.csv, label: "oxygen.csv"}
    - {path: findings/code/muse-spt0411-inner/pairing.csv, label: "pairing.csv"}
    - {path: findings/code/muse-spt0411-inner/parity.csv, label: "parity.csv"}
    - {path: findings/code/muse-spt0411-inner/peaks.csv, label: "peaks.csv"}
    - {path: findings/code/muse-spt0411-inner/requirements.txt, label: "requirements.txt"}
    - {path: findings/code/muse-spt0411-inner/results.csv, label: "results.csv"}
    - {path: findings/code/muse-spt0411-inner/selection.csv, label: "selection.csv"}
    - {path: findings/code/muse-spt0411-inner/sensitivity.csv, label: "sensitivity.csv"}
    - {path: findings/code/muse-spt0411-inner/spectra.csv, label: "spectra.csv"}
    - {path: findings/code/muse-spt0411-inner/verify.py, label: "verify.py"}
credit:
  observed_by: "ESO VLT/MUSE programme 116.28YT.001. Registration against ESA Euclid DR1."
  measured_by: "Kevin (@kevingil), with AI-assisted analysis using OpenAI Codex"
  found_by: "Kevin (@kevingil), with OpenAI Codex. See prior Euclid lens identification below."
data:
  survey: "ESO Science Archive, MUSE integral field spectroscopy"
  release: "Observed 21, 22, 24 and 25 October 2025, released October 2026"
  usage_rules: "Based on observations collected at the European Southern Observatory under ESO programme 116.28YT.001. Credit the original observers and archive. Euclid DR1 catalog used for astrometry."
known_check:
  date: "2026-12-16"
  sources: ["SIMBAD", "NED", "VizieR", "Legacy Surveys DR10", "Euclid Q1 and DR1", "SPT-GMOS", "ESO telbib", "INSPIRE", "arXiv", "SkyDex"]
  result: "The lens, outer arc and northwest spiral have prior identifications. We found no earlier explicit paired gas measurement at z ≈ 0.9219 in the records checked, including SkyDex at cb371266b6e4. Priority remains open. Additional OpenAlex queries were rate-limited."
reported_to: "not yet"
---

## Evidence

A bright cluster galaxy hides a patch of gas on its southeast side. Four nights of VLT/MUSE spectra reveal the same oxygen doublet there and near a spiral 6.53″ to the northwest. We propose the **paired gas redshift** for review. A could repeat part of the source visible in B. The data also allow an extended galaxy or neighboring galaxies.

## Measured

| Fixed aperture | A · southeast | B · northwest |
|---|---:|---:|
| RA, Dec in degrees | 62.796127, −48.327938 | 62.794372, −48.326549 |
| [O II] fit, z | 0.921886 | 0.921936 |
| Four individual fits, range | 0.921857–0.921912 | 0.921901–0.921971 |
| Free doublet spacing in air | 5.397 Å | 5.350 Å |

The fitted redshifts differ by about 8 km/s. Their last digits exceed the absolute calibration. Both doublet spacings agree with the expected 5.35 Å. Hβ supports both identifications near the red edge of the detector, where sky subtraction is less secure.

Eight distinct exposures contribute to four nightly blocks. Both peaks recur on every night and survive changes in extraction radius and local sky subtraction. The observations share one instrument and pipeline. We recognized the doublet after inspecting both halves of a search with 136 positive and 140 negative trials. The line fits and lens tests are exploratory.

## Interpretation

The gas emitted this light about 7.61 billion years ago in Planck18 cosmology. The stellar structure, magnification and galaxy count are uncertain.

A circular isothermal lens fails to explain both angular scales. With a more flexible mass model constrained by magnesium absorption in the outer arc, the best later-night spectral error is 1.625. A model with two gas velocity fields gives 1.633 in the same units. Fitting the mass to both regions and the arc improves that score to 1.587. The models differ in flexibility and the samples are correlated. These small differences cannot establish a counterimage.

## Prior work

[SPT-GMOS](https://arxiv.org/abs/1609.05211) identified the lens. [Euclid Q1, Fig. 8b](https://arxiv.org/pdf/2503.15330v1#page=10) flagged the spiral near B. [Euclid DR1, Fig. 1](https://arxiv.org/pdf/2611.15891#page=4) measured the separate outer arc at z = 1.771. B lies 0.39″ from Legacy Surveys DR10 brick 0626m482 object 16842. We found no earlier explicit paired gas measurement in the sources checked. Priority remains open.

## Reproduce

See methods.txt for controls, limitations and the full commands. The first command refits bundled spectra. The others check ESO cutouts and score the supplied models.

```bash
d=findings/code/muse-spt0411-inner
python3 "$d/verify.py"
python3 "$d/verify.py" --archive muse-cache
python3 "$d/lens_check.py" muse-cache
```

## Corrections

No corrections recorded.
