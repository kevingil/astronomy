# ACT J0414 emission knot

[← Findings](../) · [SkyDex draft](skydex/findings/muse-act0414-200.md) · [Reproduction files](skydex/findings/code/muse-act0414-200/) · [Independent image and catalog checks](../../research/ab/catalog/ACT.md)

**Candidate compact emitter at z ≈ 0.71085.** On 16 November 2025 a faint oxygen line gave a precise prediction for a second, stronger one. MUSE recorded both in the same place on 24 November. Light from this gas took about 6.55 billion years to reach us in Planck18 cosmology.

| Narrowband map | Independent nights |
|---|---|
| ![MUSE oxygen in cyan against nearby continuum. The white marks show the target.](skydex/findings/assets/muse-act0414-200/field.webp) | ![Both oxygen lines with weaker Hβ and Hγ at the expected wavelengths](skydex/findings/assets/muse-act0414-200/spectra.webp) |

The fitted peak is at **63.547706°, −46.207190°**. The nearest entry in the catalogs checked is a DES detection 3.22″ away. Faint structure is visible at the position in Euclid images. We found no earlier explicit redshift assignment to this knot. An emitting region in a larger galaxy remains possible.

## What holds up

The stronger oxygen line appears in all five products across four observing blocks. Its redshift changes by less than 0.00001 across the three combined apertures. The ratio of the two lines varies from 2.06 to 3.00. Hydrogen offers weaker support. [Aperture results](skydex/findings/code/muse-act0414-200/results.csv) give the individual fits. The [controls](skydex/findings/code/muse-act0414-200/contrast.csv) include two high-scoring inverted map positions that failed the spectral check.

The [cluster is a known lens](https://arxiv.org/pdf/2503.15330v1). The apparent shape changes with aperture and image processing. Independent spectroscopy and a lens model would help establish the host and possible magnification. No intrinsic size, age or galaxy classification is claimed.

## Submission decision

**Ready for submission as a candidate compact emission-line source.** The [SkyDex draft](skydex/findings/muse-act0414-200.md) covers peak 200 only. The [separate peak 192](../../research/ab/catalog/ACT.md) still lacks a confirming line. No public SkyDex submission has been made.

The archive replay reproduced z = 0.710852 from the stronger oxygen line and the controls on both nights. See the [verification script](skydex/findings/code/muse-act0414-200/verify.py) and [original catalog checks](../../research/ab/prior/checker.md).
