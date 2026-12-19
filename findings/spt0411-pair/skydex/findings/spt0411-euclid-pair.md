---
id: spt0411-euclid-pair
name: "Two redshifts in one Euclid source toward SPT J0411"
short_description: "Two galaxies may overlap in the sky despite very different light travel times."
claim: "Candidate galaxy superposition in a single Euclid MER segment. VLT/MUSE places gas at z ≈ 0.32046 preferentially at the fainter VIS peak, while the brighter peak shows stellar absorption at z ≈ 0.4240."
claim_type: candidate
kind: "Candidate projected galaxy pair from spatially resolved spectroscopy"
uat: [2171, 459]
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords: {ra_deg: 62.8031858022, dec_deg: -48.3167906344}
identifiers:
  - "Euclid DR1 J041112.805-481900.99"
  - "Euclid DR1 J041112.804-481900.98"
  - "Euclid DR1 deep MER object -628033555483169418"
  - "Euclid Q1 VIS 003607-00-1 3-6.E NUMBER 3648"
  - "Euclid Q1 VIS 003607-00-1 3-6.E NUMBER 3647"
  - "J041112.76-481900.4"
  - "J041112.81-481901.0"
viewer: figure
images:
  cutout: findings/assets/spt0411-euclid-pair/cutout.webp
  cutout_label: "VLT/MUSE [O III] 5007 · four blocks · north up, east left"
  fov_arcsec: 2.4
  scale_label: "2.4″ field"
  figure: findings/assets/spt0411-euclid-pair/comparison.webp
  figure_caption: "Upper panels show the oxygen map and gas fits. Ratios below one favor 3648. Below, 3647 consistently gives z ≈ 0.4240 while the stellar result for 3648 depends on the template."
summary_rows:
  - {label: "Merged Euclid ID", value: "Euclid DR1 J041112.805-481900.99", dim: "Deep MER segment 101284308016352"}
  - {label: "Optical separation", value: "0.777″", dim: "PA 323.6° (NW / SE)"}
  - {label: "NW peak gas (3648)", value: "z ≈ 0.32046", dim: "J041112.76-481900.4 · all 20 maps"}
  - {label: "SE peak starlight (3647)", value: "z ≈ 0.4240", dim: "J041112.81-481901.0 · two templates"}
  - {label: "Estimated lookback gap", value: "0.89 Gyr", dim: "Planck18, if associated"}
reproduce:
  command: "python3 findings/code/spt0411-euclid-pair/verify.py && python3 findings/code/spt0411-euclid-pair/controls.py && python3 findings/code/spt0411-euclid-pair/stellar.py"
  data_inputs: "ESO 116.28YT.001 blocks 4468235, 4468238, 4468241 and 4468244. Euclid Q1 VIS, Q1 and DR1 MER maps and two SDSS templates. URLs and hashes in the attached tables."
  files:
    - {path: findings/code/spt0411-euclid-pair/README.md, label: "README.md"}
    - {path: findings/code/spt0411-euclid-pair/archive.py, label: "archive.py"}
    - {path: findings/code/spt0411-euclid-pair/block0.csv, label: "block0.csv"}
    - {path: findings/code/spt0411-euclid-pair/block1.csv, label: "block1.csv"}
    - {path: findings/code/spt0411-euclid-pair/block2.csv, label: "block2.csv"}
    - {path: findings/code/spt0411-euclid-pair/block3.csv, label: "block3.csv"}
    - {path: findings/code/spt0411-euclid-pair/centers.csv, label: "centers.csv"}
    - {path: findings/code/spt0411-euclid-pair/compact.csv, label: "compact.csv"}
    - {path: findings/code/spt0411-euclid-pair/controls.csv, label: "controls.csv"}
    - {path: findings/code/spt0411-euclid-pair/controls.py, label: "controls.py"}
    - {path: findings/code/spt0411-euclid-pair/figure.py, label: "figure.py"}
    - {path: findings/code/spt0411-euclid-pair/inputs.csv, label: "inputs.csv"}
    - {path: findings/code/spt0411-euclid-pair/measurements.csv, label: "measurements.csv"}
    - {path: findings/code/spt0411-euclid-pair/optical.csv, label: "optical.csv"}
    - {path: findings/code/spt0411-euclid-pair/prior.csv, label: "prior.csv"}
    - {path: findings/code/spt0411-euclid-pair/products.csv, label: "products.csv"}
    - {path: findings/code/spt0411-euclid-pair/replay.py, label: "replay.py"}
    - {path: findings/code/spt0411-euclid-pair/requirements.txt, label: "requirements.txt"}
    - {path: findings/code/spt0411-euclid-pair/segments.csv, label: "segments.csv"}
    - {path: findings/code/spt0411-euclid-pair/sources.csv, label: "sources.csv"}
    - {path: findings/code/spt0411-euclid-pair/stellar.py, label: "stellar.py"}
    - {path: findings/code/spt0411-euclid-pair/templates.csv, label: "templates.csv"}
    - {path: findings/code/spt0411-euclid-pair/verify.py, label: "verify.py"}
credit:
  observed_by: "ESO VLT/MUSE programme 116.28YT.001 and ESA Euclid Collaboration"
  found_by: "Kevin (@kevingil), with OpenAI Codex. Euclid had already detected both sources."
  measured_by: "Kevin (@kevingil), with OpenAI Codex"
data:
  survey: "ESO Science Archive and ESA Euclid"
  release: "MUSE observations on 25, 30 and 31 October 2025, Euclid Q1 and DR1, SDSS spDR2-023 and 024"
  usage_rules: "Based on observations collected at the European Southern Observatory under ESO programme 116.28YT.001, ESA Euclid Collaboration data and SDSS spectral templates."
known_check:
  date: '2026-12-17'
  sources: [Euclid Q1, Euclid DR1, SPT-GMOS, SIMBAD, NED, VizieR, ESO telbib, INSPIRE, arXiv, DataCite, Zenodo, SkyDex]
  result: "Both peaks were already recorded. No prior assignment of both redshifts found in the checked sources. Broad VizieR queries failed, OpenAlex rate-limited and exact searches missed known papers. Priority remains open."
reported_to: not yet
---

## Plain-language summary

A patch of sky that Euclid groups into one catalog entry may contain two galaxies, one far behind the other. If the gas belongs to the fainter galaxy, the light we see from the brighter one set out nearly 900 million years earlier.

## Introduction

The [Euclid Q1 visible-light catalog](https://eas.esac.esa.int/sas-dd/data?TAPCLIENT=ASTROQUERY&RELEASE=q1&FILE_NAME=EUC_VIS_SWL-CAT-003607-00-1-0000000__20241016T234235.448549Z.fits&RETRIEVAL_TYPE=FILE) already separates northwest peak 3648 (`J041112.76-481900.4`) and southeast peak 3647 (`J041112.81-481901.0`) by 0.777″ (PA 323.6°) on detector 3-6.E of frame 3607-00-1. Yet all 13 Q1 and DR1 merged-catalog maps checked here assign both positions the same label within each map, including deep-survey entry `Euclid DR1 J041112.805-481900.99` (segment 101284308016352; wide-survey `Euclid DR1 J041112.804-481900.98`). Can the light be separated by redshift?

## Methods

An earlier search of these MUSE data selected emission near z = 0.32047, so we compared single-emitter fits at each position for five gas features in four observing blocks. We shifted the positions by 0.12″ in 16 directions and tested artificial sources at both locations in nearby wavelength bands. We also fit six neighboring light profiles together, masked gas lines and compared the remaining starlight against two SDSS templates in each half of the data and the full stack.

## Results

All 20 gas maps favored the fainter peak, 3648, even under the least favorable tested shifts, with squared residual ratios at most 0.474. Four unblended lines gave a mean gas redshift of 0.32046 (individual fits 0.32043–0.32051), while both stellar templates gave 0.4240 for brighter 3647. For 3648, template 024 gave 0.3206–0.3208 in the joint fits, but template 023 usually favored the higher redshift, as did simple apertures.

## Discussion

These results favor a projected galaxy pair with estimated Planck18 lookback times of 3.72 and 4.61 billion years, conditional on the gas association. The maps share calibration, extended gas could contribute, and independent spectroscopy resolving the faint starlight would test the interpretation. The nearest [SPT-GMOS redshift](https://arxiv.org/abs/1609.05211) is 6.8″ away and the [Euclid lens paper](https://arxiv.org/abs/2611.15891) reports the cluster and arc, so neither establishes this pair’s redshifts. We claim no discovery priority.
