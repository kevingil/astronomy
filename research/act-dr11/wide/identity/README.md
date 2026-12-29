# ACT 192 in optical and infrared light

[Image and spectrum comparison](act192.pdf) · [Earlier imaging](../README.md) · [Prior identification search](../../../surveys/ab/catalog/ACT.md) · [Local checks](check.py)

**17 December 2026. A real optical source has supporting near-infrared light. The leading interpretation is [O II] at z ≈ 1.14654. Its distance, intrinsic shape and novelty remain unconfirmed.** The adopted optical center is ICRS 63.5537346°, −46.2073575°. This is wide trial 17, previously called ACT 192. The parent cluster is a known lens. No lens model has established the magnification or a multiple-image association at this position.

## Which identification fits?

A free fit found a 5.72 ± 0.57 Å separation. We [compared](lines.csv) Gaussian profiles for [O II], C III], C IV, Mg II and a single line on both nights and in combination. The models use a common wavelength shift, shared width, a linear continuum and red-to-blue ratios from 0.25 to 4 for pairs. Rest wavelengths for [O II] are in air. We convert to vacuum before redshifting and back to air for the MUSE wavelength grid.

All 12 comparisons of the date groups and combined spectrum favor [O II] by residual RMS. These include two extractions and fits retaining or excluding 7990–7995 Å, a noisy interval identified on inspection. With a local plane and the exclusion, the combined RMS is 13.5 for [O II] versus 37.5 for C III] and 37.6 for a single line. The fitted [O II] separation is 5.97 Å. Some individual blocks favor alternatives in the full window. The fits are descriptive and unweighted. They cannot exclude two velocity components of one transition, a blend or a double-peaked resonant line. The digits in the fitted redshift locate predictions and do not measure certainty.

## Why the distance is still open

We recorded [tests](secondary.md) before retrieving the [full spectra](inputs.csv). The five observation products represent four blocks and two nights. At fixed predicted wavelengths we used a 0.36″ Gaussian spatial profile, a local background and a Gaussian spectral width of 1.25 Å. The [spectral test](secondary.csv) compares the center with wavelength shifts 15–100 Å away. The [spatial test](control.csv) uses separate [maps](spatial.csv) at identical wavelengths, sampling a grid every 1.4″ between 2″ and 15″ away. Both scores subtract the comparison median and divide by 1.4826 times the median absolute deviation. Shared noise, selection and crowded fields preclude interpreting them as independent Gaussian significance tests.

| Prediction | Wavelength in air | Spectral contrast | Spatial contrast | Positions at least as bright |
|---|---:|---:|---:|---:|
| [O II] red member | 8004.13 Å | 8.87 | 10.04 | 0 of 294 |
| [Ne III] | 8304.52 Å | 3.50 | 3.28 | 1 of 321 |
| H9 | 8232.89 Å | 2.68 | 2.93 | 1 of 283 |
| Hδ | 8804.62 Å | 1.49 | 2.83 | 4 of 318 |
| Hγ | 9317.06 Å | 7.81 | 1.51 | 28 of 314 |

The table uses a local plane, with equal product weights. Hγ has unusually large spatial scatter at this wavelength. Its first-night spectral contrast is only 0.26. No new line passes the two-night and spatial checks. Giving each block equal weight and [omitting one block](omit.csv) in turn gives a minimum spatial contrast of 8.59 for the red [O II] component and 1.49 for [Ne III]. The latter was part of earlier selection. The H9 map's brightest nearby pixel is displaced by about 1.7″. The weak features are exploratory.

## Independent imaging and spectra

The [eight images](imaging.csv) include Euclid VIS, Y, J and H with DECam g, r, i and z. We measured [three compact references](psf.csv) per band, estimated their median Gaussian width and offset, and fitted a source with either zero or 0.12″ additional Gaussian width. Local backgrounds are planar or quadratic. All four [Y and J fits](colors.csv) exceed all 20 nearby controls in each band. Those controls overlap and describe local contrast only. [Free centers](centers.csv) stay within 0.03″ in Y and 0.10″ in J across three fit radii. The H result is more sensitive to the background. DECam has insufficient resolution and contrast here to settle a spectral break. The earlier 0.43″ × 0.27″ visible widths include instrumental and lensing effects.

We found [82 archive rows](frames.csv) for [41 distinct exposures](headers.csv) in Euclid slitless data. The four-exposure [pilot](pilot.csv) tested continuum positions and line catalog offsets under both dispersion signs. The predicted offsets do not give a validated wavelength solution. No dispersed target feature is counted. As required by the [protocol](proto.md), any future empirical calibration needs independent validation before testing for Hα near 1.409 μm. Independent spectroscopy around Hβ and [O III] near 1.044 and 1.075 μm could resolve the identification. Even a confirmed distance would leave the source's prior identification and intrinsic morphology to check.

## Reproduction

Use the project Python environment in this directory. Run python check.py to recalculate the numerical tables from the retained arrays and verify the manifests. Use python show.py for the figure. Archive regeneration in a separate working copy uses imaging.py then small.py for the image cutouts, spectrum.py for full spectra and control.py for line maps. The original archive hashes and derived files are recorded in [initial](initial.sha256), [secondary](secondary.sha256) and [derived](derived.sha256) manifests. The full-spectrum and control calculations reuse MUSE data from the original search.
