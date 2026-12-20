# Trial 226 in the SPT northeast field

[One-page comparison](trial226.pdf) · [Earlier detection](../../surveys/ab/muse/) · [Initial protocol](protocol.md) · [Offline checks](check226.py)

**The gas has a reliable spectroscopic redshift near 0.4097. A separate galaxy is unproven.** The projected emission sits on the edge of a foreground spiral arm. We found no independent optical center. A nearby ultraviolet catalog source and the structure of the neighboring gas complicate any claim of a new object.

## What the spectrum measures

The original [four-block fits](../../surveys/ab/muse/ne-knots.csv) placed [O III] 5007 and Hα about 163–170 km/s above bright trial 224. We followed up at the [circular oxygen center](shape.csv), ICRS 62.814358°, −48.317349°, about 0.05″ from the original position. This coordinate precision identifies the extraction. It is finer than the registration accuracy.

| Line | Mean fitted flux | Scatter between four blocks | Median fitted redshift |
|---|---:|---:|---:|
| [O III] 5007 | 896 | 101 | 0.40974 |
| [O III] 4959 | 343 | 92 | 0.40974 |
| Hβ | 229 | 65 | 0.40980 |
| Hα | 615 | 206 | 0.40974 |

[Flux estimates](gas.csv) use a 0.35″ Gaussian dispersion and a background plane within 1.4″. Two fixed spectral profiles with dispersion 1.3 Å account for gas at 0.40896 and 0.40975. Fluxes are in units of 10⁻²⁰ erg s⁻¹ cm⁻². The scatter is the sample standard deviation across blocks. The spread between alternative fits is a separate uncertainty. See the [line protocol](gas.md).

[Redshift fits](centers.csv) instead let the target centroid and width vary. The table uses the median over four blocks and spatial dispersions of 0.30″, 0.35″ and 0.40″, fitting the plane and retaining a second profile at 0.40896. Under both one- and two-profile fits with a plane, [O III] 5007 and Hα give 0.40971–0.40977. Omitting the plane moves the corresponding medians to 0.40962–0.40967. This is expected where the brighter gas enters the aperture. We used rest-frame air wavelengths and converted both rest and observed values to vacuum.

At z = 0.40975, Planck18 gives a luminosity distance of 2.305 Gpc, lookback time of 4.50 billion years and 5.62 proper kpc per arcsecond. The 2.61″ separation from 224 would be about 14.7 kpc in projection at the same cosmological distance. Peculiar velocities and distance-model uncertainty are excluded. The redshift belongs to the gas. Its distance does not identify a stellar host.

## Does 226 have its own shape and velocity field?

The primary [oxygen and Hα maps](maps.npz) come from fits of the two line profiles and a linear spectral baseline in every spatial pixel. The pairs are blocks 0–1 from 25 and 30 October 2025, then 2–3 from 31 October. Circular fits at radius 1.2″ place the oxygen peaks 0.036″ apart. The Hα positions are 0.044″ and 0.245″ from the corresponding oxygen peaks. Combined circular widths are 0.75″ in oxygen and 0.77″ in Hα. The [local reference fits](native.csv) are about 0.75–0.90″ across. The predeclared 20% extension requirement fails. The reference is a compact continuum source and provides an approximate blur estimate. We cannot give an intrinsic diameter.

The [velocity comparison](compare.md) used 14 samples spaced by 0.2″ between 226 and 224. Wavelength grids differed by up to 0.02 Å. We used cubic interpolation on the common range. Within each transition we removed a linear baseline fitted at 8–16.7 Å from the midpoint. Training amplitudes predict the opposite pair of blocks. Scores are mean squared residuals divided by the training sideband variance, with a floor on the noise dispersion of 0.6 times its median over the samples.

| Line | Smooth change, early → late | Fixed pair, early → late | Smooth change, late → early | Fixed pair, late → early |
|---|---:|---:|---:|---:|
| [O III] 5007 | 4.95 | 31.21 | 7.03 | 22.30 |
| [O III] 4959 | 1.07 | 4.10 | 1.43 | 2.08 |
| Hβ | 0.42 | 2.27 | 0.98 | 3.59 |
| Hα | 8.64 | 58.64 | 8.54 | 75.60 |

Smaller values indicate better prediction in the 0.6–2.0″ interval. [Full scores](models.csv) and [per-position values](profiles.csv) show a limitation. Bright regions dominate this comparison. Near 0.6–1.0″ the fixed pair sometimes does better. In the [follow-up](refinement.md), allowing the bright component a linear velocity gradient narrows the gap. For [O III] 5007 the constant-width pair scores 3.12 versus 3.31 for a free single profile in one direction, then 3.31 versus 2.45 in the other. See [flexible fits](flex.csv). A gradient could be rotation, superposed light or more complex gas motion. The fits cannot establish a common dynamical system or a separate one. No new observing dates enter these comparisons.

## What the imaging shows

We fitted local quadratic backgrounds plus compact Gaussian profiles at the gas position in the Euclid deep VIS mosaic, Q1 and [11 DR1 visit mosaics](visits.csv). Groups A and B alternate rows of the recorded visit list, with six and five mosaics. The deep mosaic and Q1 share input exposures with these visits. The [fixed-position fits](optical.csv) in both groups are below one robust scatter of nearby comparison positions at every tested width. These local backgrounds include structured light and do not give a calibrated limiting magnitude.

The strongest [local residual](ridge.csv) in the compact fit is about 0.4″ east and 0.2″ north in both groups. The [direct images](maxima.csv) have no local maximum within 1.47″ after smoothing at 0.07″, 0.12″ or 0.20″. A ridge traced after inspecting the maps connects this residual toward the foreground spiral. In both visit groups the ridge fades toward 226 while the [foreground Hα map](more.npz), summed from 8276 to 8289 Å, also declines. The [O III] signal at the higher redshift rises along this path. This is consistent with projected overlap. We cannot assign the residual a unique redshift.

The [position checks](sources.csv) use the existing NED and SIMBAD cones which include 226, the DR1 merged positions, DR11 primary rows, visible peaks and three Q1 detector samples. GALEXASC J041115.54−481902.2 lies 0.99″ away. Its ultraviolet source position cannot separate the foreground and background light. The three Q1 nearest entries are 2.47–2.50″ away. These partial catalog checks do not establish priority.

The next decisive measurement would resolve the stellar continuum and absorption velocities across the arm and the neighboring gas at substantially better than the current ≈0.8″ seeing. Until then retain the classification **gas only**.

## Reproduction

Run python check226.py from the project environment. To reproduce in a separate working copy, retain the original directory layout and cached survey inputs. Use line226.py, summarize.py, visits.py, host226.py, strip226.py, models.py, flex.py, gas.py, centers.py, cross.py, ridge.py and page.py in that order. The [initial hashes](prior.sha256), [model inputs](stages.sha256), [refinement inputs](refined.sha256), [spectral inputs](line.sha256) and [output hashes](products.sha256) distinguish stages. The audit recomputes the shape, imaging and model comparisons on saved arrays. Source retrieval and free spectral fits require the original data to rerun.
