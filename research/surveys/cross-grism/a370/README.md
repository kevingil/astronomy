# Abell 370 · cross-filter test

**The sole passing position is a foreground star.** None of the nine positive predictions offset by more than 0.15″ from the nearest Webb catalog center passed the Hα test. No new galaxy, form or distance is established here.

[Protocol](protocol.md) · [Frozen predictions](trials.csv) · [Scores](results.csv) · [Nearest sources](summary.csv) · [Reproduction](replay.md)

## What passed and why it fails as a discovery

Trial 6 is at ICRS 39.990802°, −1.619101°. The oxygen pattern would imply z ≈ 5.43. At the predicted Hα wavelength the row and column contrasts are 6.49 and 2.73, above the fixed thresholds. Hβ scores are negative in both directions.

* [Gaia DR3 2496829931305321856](gaia.csv) has G = 16.29, parallax 0.355 ± 0.071 mas and measurable proper motion. Linear propagation from epoch 2016.0 to [the Webb dates](motion.csv) gives a separation of 0.022″, ignoring sub-milliarcsecond annual parallax. Webb F182M label 5963 is 0.009″ away. The [16 catalog matches](photometry.csv) record a very bright source.
* There are [13 trial grid solutions](aliases.csv) within 1″ of trial 6, including 11 positives at incompatible redshifts. Trial 11 falls on the same diffraction pattern. A bright spectrum can generate correlated features in several filters. The observations give no secure evidence of a superposed emitter. The formal high redshift must not be used for distance.

## Method and controls

[Program 3538](https://www.stsci.edu/jwst-program-info/download/jwst/pdf/3538/) has [64 detector frames](../A370-inputs.csv) across four filters and two directions. Modules A and B were simultaneous. We searched F300M and F335M for candidate [O III] pairs, using only positions where both direct and dispersed coordinates were covered. [Sampled common areas](area.csv) run from roughly 3.94 to 6.08 square arcminutes with at least two frames per line and direction at the listed wavelengths. These areas overlap. We [froze](freeze.sha256) 49 positive and 15 negative trials before sampling Hα at the predicted locations in F410M and F460M. No negative trial passed.

The [conditional control](controls.md) moved all 49 positive predictions together, retaining the strongest Hα score per shift. Among 4,096 [shifts](offsets.csv), 2,145 retained every prediction. Three of those passed the screen and two scored at least as highly as trial 6. These local comparisons miss the effect of a bright foreground spectrum at its actual sky position. They cannot supply a global false-alarm probability for this search.

## The nine larger offsets

![Webb continuum and candidate oxygen-band images with the positions circled](images.png)

The [cutouts](stamps.csv) span 2.7″, north up, east left. The circles have radius 0.15″. Each label gives the distance to the nearest catalog center in that image. The selection uses the smallest separation over [all 16 catalogs](matches.csv). Trial 46 is 0.127″ from a [known cluster galaxy](known.csv) at z = 0.3768. Trial 32 has a large row contrast of 9.80 in the hydrogen test, with −0.42 in the column test. None of these offset positions has both a corroborating line and secure separate stellar morphology.

## Reversing the line selection

The [exploratory rerun](balmer.md) allowed a weaker 4960 component by selecting 5008 and Hα first. All three positive [two-line survivors](two-line-matches.csv) are within 0.12″ of the Gaia position. Two negative controls also passed. [None](balmer.log) met the additional 4960 and Hβ requirements. This reuses the original data.
