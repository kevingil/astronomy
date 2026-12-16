---
id: muse-spt0411-inner
name: "SPT J0411 inner pair"
short_description: "Oxygen and hydrogen link two patches of light across a cluster galaxy."
claim: "Four MUSE nights put two emission peaks at z ≈ 0.9219. The southeast peak is a candidate counterimage of the previously flagged northwest spiral in SPT-CL J0411−4819."
claim_type: candidate
kind: "Candidate gravitational lens counterimage"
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
  result: "The lens, outer arc and northwest spiral have prior identifications. No explicit paired z ≈ 0.922 measurement or corresponding southeast counterimage identification was found in the records checked. Priority remains open."
reported_to: "not yet"
---

## Evidence

The foreground cluster galaxy hides much of region A in ordinary light. Isolating the light of ionized oxygen reveals a curved structure across its southeast side. Region B sits on the opposite side of the galaxy. Four nights of spectroscopy place the gas at nearly the same redshift in both regions. We propose that A could be another image of B.

There is substantial prior work here. [SPT-GMOS](https://arxiv.org/abs/1609.05211) identified the strong lens. [Euclid Q1, Fig. 8b](https://arxiv.org/pdf/2503.15330) already labels a **lensed spiral** near B. [Euclid DR1, Fig. 1](https://arxiv.org/pdf/2611.15891#page=4) measured z = 1.771 ± 0.006 for the larger arc. That arc lies outside the two regions studied here. Our candidate concerns the **association of the central oxygen feature with the northwest spiral at z ≈ 0.922**. A confirmed association would give the cluster a second lensed source redshift.

## Measured

| Fixed aperture | A · southeast | B · northwest |
|---|---:|---:|
| RA, Dec in degrees | 62.796127, −48.327938 | 62.794372, −48.326549 |
| [O II] fit, z | 0.921886 | 0.921936 |
| Four individual fits, range | 0.921857–0.921912 | 0.921901–0.921971 |
| Free doublet spacing in air | 5.397 Å | 5.350 Å |
| Fitted red / blue amplitude | 1.37 | 1.47 |
| Observed Gaussian width σ | 1.06 Å | 1.72 Å |
| Hβ contrast, first / last two nights | 12.31 / 5.67 | 8.54 / 4.27 |

These are fit outputs. Calibration, blending and spatial gradients limit the precision. The fixed apertures are 6.53″ apart. Their radial velocity difference from the fits is about 8 km/s, below a MUSE spectral pixel. The measured widths include seeing, velocity mixing and instrumental broadening. The two line profiles differ substantially.

We fit a linear continuum and two Gaussians with common width, using vacuum [O II] wavelengths 3727.092 and 3729.875 Å converted to observed air wavelengths. The predicted separation is 5.35 Å. Allowing the spacing to vary gives the independent check above. The weaker Hβ line appears near 9343 Å on the short remaining baseline at the red end of MUSE. Sky residuals are a concern there. Hδ and Hγ add support in A. In B the combined Hδ contrast is about 4 and Hγ is marginal. The line contrasts are relative to the local median absolute deviation scaled to Gaussian noise. They carry no global false-alarm probability.

### Selection and checks

Within 17″ of the central pointing, the first two nights yielded 136 positive and 140 negative extrema above five robust spatial scatters over the searched channels from 4800 to 9300 Å. We excluded 5778–5990 Å and high-noise channels. At the fixed positions and wavelengths, 36 positive and 17 negative trials exceeded four spectral scatters in each half with a consistent sign across nights. These include multiple lines, sky residuals and absorption features. See selection.csv, trials 189 and 190. The original unresolved oxygen template did not select a multi-line solution. We recognized the resolved pair after seeing both halves. The line fits, Hβ extension and lens tests are exploratory.

The four blocks contain eight distinct raw exposures. We aligned their continuum images and tied the first to 26 Euclid sources with median residual 0.087″. A and B are present in each oxygen map. Against the same wavelength elsewhere in each block, both exceed 43 robust scatters and the most negative excursion reaches −6.58. We repeated extraction with 0.5″, 0.7″ and 1.0″ radii and a local sky annulus. The fitted combined redshifts remain within 0.0001 of 0.9219. These tests support real line emission. The observations share one instrument and pipeline.

## Inferred

In Planck18 cosmology the light left the gas about **7.61 billion years ago**. This dates the light. The age, magnification and intrinsic size of the source are unknown.

### Can a lens explain both regions?

We measured local maxima in a doublet map separately from the original fixed apertures. They lie 1.48″ and 4.89″ from the central galaxy, within 4.7° of opposition. Their radial velocity gradients have the same sign and their tangential gradients have opposite signs in 1″ apertures. The latter test weakens at 1.5″.

A circular isothermal model needs an Einstein radius of 3.18″. Scaling an assumed 7.5″ outer arc radius to the smaller source redshift predicts 5.38″. **That model fails.** A shallower circular surface density proportional to radius to the power −0.435 can fit the radii by construction. Its predicted inner positions have sufficiently bright emission at only **22 of 40** sampled points. The median absolute velocity mismatch for those 22 is 10 km/s. The samples are correlated and the count depends on threshold. The model's possible third image lies in blended light. We cannot count it as a detection.

## Confidence

The gas redshift is well supported. The interpretation as multiple images remains uncertain. A continuous galaxy, interacting galaxies at a common redshift or a projection could also produce this structure. Spatially resolved modeling of the cluster and its member galaxies should predict the missing red wing, parity, brightness and any counterimages before claiming a second source plane.

## Prior checks and limitations

B lies 0.39″ from Legacy Surveys DR10 brick 0626m482 object 16842. A is projected on the brightest cluster galaxy. Euclid Q1's illustration already draws attention to this region. We checked nearby catalog objects and redshifts, lens lists including Diehl and Jacobs, SPT-GMOS, the Euclid papers, programme bibliography and SkyDex. Those searches can miss unpublished models, untabulated positions or a different identifier. We welcome earlier references. We make no claim of priority for the galaxy or lens.

## Reproduce

Use Python 3.12 and requirements.txt. Run the following from the repository root. The first check refits the bundled spectra. The second retrieves about 0.75 GB of public FITS cutouts, checks science-array hashes and raw exposure identities and redoes the extraction. The last two commands replay the conditional geometry in the working directory and redraw the figures.

```bash
d=findings/code/muse-spt0411-inner
python3 "$d/verify.py"
python3 "$d/verify.py" --archive muse-cache
python3 "$d/geometry.py" muse-cache
python3 "$d/figure.py" .
```

The cyan overlay uses a 15.6 Å full selection window centered at 7163.6 Å with nearby continuum subtracted, smoothed with σ = 0.22″ and displayed with an inverse hyperbolic sine stretch. The underlying amber image is nearby continuum. These display choices do not enter the spectral fits.

## Corrections

No corrections recorded.
