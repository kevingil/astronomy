---
id: spt0411-euclid-pair
name: "Which source emits the lines in SPT J0411?"
short_description: "Five emission features favor the fainter member of a close optical pair in a crowded cluster field."
claim: "Candidate assignment of gas at z ≈ 0.32046 to the position of Euclid Q1 VIS source 3648 over neighboring 3647 in frame 3607-00-1, detector 3-6.E, using four VLT/MUSE blocks."
claim_type: candidate
kind: Spatially resolved emission-line spectroscopy
uat: [2171, 459]
moving: false
discoverer: Kevin (@kevingil)
discovered_date: '2026-12-17'
coords: {ra_deg: 62.8031858022, dec_deg: -48.3167906344}
identifiers: ["Euclid Q1 VIS 003607-00-1 3-6.E NUMBER 3648"]
viewer: figure
images:
  cutout: findings/assets/spt0411-euclid-pair/cutout.webp
  cutout_label: "VLT/MUSE [O III] 5007 · four blocks · north up, east left"
  fov_arcsec: 2.4
  scale_label: "2.4″ field"
  figure: findings/assets/spt0411-euclid-pair/comparison.webp
  figure_caption: "Euclid positions on the MUSE gas map. Each row shows four observing blocks. A ratio below one favors source 3648."
summary_rows:
  - {label: "Gas redshift", value: "≈ 0.32046"}
  - {label: "Optical separation", value: "0.777″"}
  - {label: "Maps favoring 3648", value: "20 of 20", dim: "Five features in four blocks with shared calibration"}
  - {label: "Worst residual ratio", value: "0.474", dim: "Includes 0.12″ registration shifts"}
reproduce:
  command: "python3 findings/code/spt0411-euclid-pair/verify.py && python3 findings/code/spt0411-euclid-pair/controls.py"
  data_inputs: "ESO programme 116.28YT.001, blocks 4468235, 4468238, 4468241, 4468244. Euclid Q1 VIS 003607-00-1 detector 3-6.E. See inputs.csv and optical.csv."
  files:
    - {path: findings/code/spt0411-euclid-pair/README.md, label: "README.md"}
    - {path: findings/code/spt0411-euclid-pair/archive.py, label: "archive.py"}
    - {path: findings/code/spt0411-euclid-pair/controls.csv, label: "controls.csv"}
    - {path: findings/code/spt0411-euclid-pair/controls.py, label: "controls.py"}
    - {path: findings/code/spt0411-euclid-pair/figure.py, label: "figure.py"}
    - {path: findings/code/spt0411-euclid-pair/inputs.csv, label: "inputs.csv"}
    - {path: findings/code/spt0411-euclid-pair/measurements.csv, label: "measurements.csv"}
    - {path: findings/code/spt0411-euclid-pair/optical.csv, label: "optical.csv"}
    - {path: findings/code/spt0411-euclid-pair/requirements.txt, label: "requirements.txt"}
    - {path: findings/code/spt0411-euclid-pair/verify.py, label: "verify.py"}
credit:
  observed_by: "ESO VLT/MUSE programme 116.28YT.001 and ESA Euclid Collaboration"
  found_by: "Kevin (@kevingil), with OpenAI Codex. Euclid had already detected both sources."
  measured_by: "Kevin (@kevingil), with OpenAI Codex"
data:
  survey: "ESO Science Archive and ESA Euclid"
  release: "MUSE observations of 25, 30 and 31 October 2025 and Euclid Q1 VIS"
  usage_rules: "Based on observations collected at the European Southern Observatory under ESO programme 116.28YT.001 and ESA Euclid Q1 catalog measurements."
known_check:
  date: '2026-12-17'
  sources: [Euclid Q1, Euclid DR1, SPT-GMOS, SIMBAD, NED, VizieR, ESO telbib, INSPIRE, SkyDex]
  result: "Both optical peaks were cataloged. The nearest SPT-GMOS redshift is 6.80″ away. Broad VizieR requests failed and the targeted SPT-GMOS mirror query succeeded. Source-level spectroscopy searches remain incomplete. No priority claim."
reported_to: not yet
---

## Plain-language summary

Two patches of starlight overlap in the direction of SPT-CL J0411−4819. Five features from glowing gas consistently fall closer to the fainter patch in our model comparison.

## Introduction

The [Euclid Q1 VIS catalog](https://eas.esac.esa.int/sas-dd/data?TAPCLIENT=ASTROQUERY&RELEASE=q1&FILE_NAME=EUC_VIS_SWL-CAT-003607-00-1-0000000__20241016T234235.448549Z.fits&RETRIEVAL_TYPE=FILE) separates sources 3648 and 3647 by 0.777″. Both carry extraction flags of 3, so assigning a spectrum by proximity to the brightest light could be misleading. The numbers apply only to detector 3-6.E of frame 3607-00-1.

## Methods

An earlier search of these same observations selected the emission near z = 0.32047. We compared continuum-subtracted maps of [O II], Hβ, [O III] 4959 and 5007, and Hα in four MUSE blocks spanning three nights. At each optical position we fitted a Gaussian with adjustable width and a tilted background, then repeated the comparison with 16 registration shifts of 0.12″.

## Results

All 20 maps favored 3648. At nominal positions the ratio of squared residual sums for 3648 versus 3647 ranged from 0.074 to 0.339. Even comparing the worst tested shift for 3648 with the best for 3647, the largest ratio was 0.474.

Fitting both optical profiles simultaneously gave a mean gas redshift of 0.32046 from the four unblended lines. Individual fits spanned 0.32043–0.32051, excluding calibration systematics. Artificial sources placed at either position in sideband images were assigned correctly in all 40 tests per position at the tested strengths.

## Discussion

The [SPT-GMOS redshift survey](https://arxiv.org/abs/1609.05211) lists a galaxy at z = 0.433097 about 6.80″ away. Its redshift cannot identify this gas. The maps share calibration, and the artificial tests reuse backgrounds. Neither count measures discovery significance.

The comparison favors one location under a single-emitter model. It cannot exclude extended gas or contributions from both sources. Independent spectroscopy resolving the stellar absorption of each component could test the host assignment. Both optical sources were already known and earlier spectroscopy may exist.
