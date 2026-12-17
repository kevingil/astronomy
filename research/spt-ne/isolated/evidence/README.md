# What the additional observations tell us about 379

[One-page comparison](followup.pdf) · [Original search](../) · [Initial plan](plan.md) · [Velocity test](velocity.md) · [Host test](host.md) · [Offline audit](audit379.py)

**One compact emission candidate, also found as trial 225.** ICRS 62.8170103°, −48.3168455°. The best working identification is [O III] 5007 at z ≈ 0.40994. The Planck18 luminosity distance of 2.31 Gpc depends on that identification. We do not have a secure distance, a resolved host or evidence of discovery priority. A gas concentration associated with the neighboring system remains plausible.

## Spectral evidence

The [ESO MUSE-DEEP cube](cube.csv) uses the same eight exposures and four blocks as before. The [five spectral cutouts](bands.csv) have matching provenance. We matched continuum peaks outside the target area to the earlier Euclid VIS list. The [28 retained fits](alignment.csv) give a median correction of +2.61 and +3.23 pixels from the nominal WCS to the observed positions, with scatter of about 0.05″ per axis. We applied the original plane plus Gaussian extraction at the corrected position, using the 7059.368 Å mean primary wavelength. All fluxes below are in 10⁻²⁰ erg s⁻¹ cm⁻².

| Proposed line | Flux | Formal error | Control scatter | Contrast |
|---|---:|---:|---:|---:|
| [O III] 5007 | 381 | 24 | 33 | 11.62 |
| [O III] 4959 | 94 | 23 | 34 | 2.77 |
| Hβ | 105 | 26 | 38 | 2.80 |
| Hα | 117 | 38 | 62 | 1.82 |
| [O II] pair | 242 | 50 | 83 | 2.96 |

[Full precision](scores.csv). Formal errors propagate diagonal STAT variance only. Spatial and spectral covariance and real sources affect the control scatter. Contrast subtracts the control median and divides by the median absolute deviation scaled for a normal distribution. The [earlier test](../test.md) required three support groups above three scatters. One passed originally. None crosses three here. Changing the wavelength after fitting the full dataset cannot retrospectively change that result.

In the four original blocks, [omitting the primary line](velocity.csv), the early and late support maps peak 0.2″ and 0.0″ from the target. The respective velocity maxima are +30 and −15 km/s relative to the primary on the 15 km/s grid. The [two stronger controls](other.csv) in each group are both 6.4″ west in the neighboring complex. At independent velocity maxima nine of 432 controls outrank the combined target. These ranks are exploratory. The four lines were already inspected. [Three fainter transitions](faint.csv) give no additional convincing peak. Hδ is in the laser exclusion region.

[Light spreading](wings.csv) from the gas 3.5″ to 11.4″ west is unlikely to cause the compact peak. We treated all positive narrow-band pixels in that region within ±5″ north as additional emitters. We convolved those pixels again with a Moffat fit to reference 0 and two broader profiles. After fitting the local plane, all three give small negative residuals below 0.1% of the measured narrow-band amplitude in absolute value. This is a sensitivity test of smooth optical wings. [Strips](bridge.csv) from 1.6″ to 3.6″ along three directions toward the gas have inconsistent broad-band contrasts against parallel flanks 1.6″ away. A faint or curved connection could be missed.

## Optical checks

The [deep VIS profile](host.csv) never exceeds 1.16 control scatters across six fits. Q1 reaches 3.18 with a 0.08″ dispersion and 0.65″ fitting radius, dropping to 2.63 at 0.90″. The [11 DR1 visit mosaics](visits.csv) give [19 nJy](persistent.csv) in the same compact fit on mosaic 122653, whose observations overlap Q1. The other ten have a median of 0.55 nJy. The products share underlying exposures.

On 7 September 2024, three 560.52 s VIS exposures from observation 3607 cover the position on the checked detectors. The fourth predicted position lies outside quadrant 3-6.H. We inspected the three covering exposures in [Q1](strips.csv) and again in [DR1](rerun.csv). Dither 00 has a central value of 1974 ADU versus 33 locally, with flag 16777233 versus the common 16777216. The low bits are set on three adjacent Q1 pixels. A single-exposure event or detector artifact could bias this apparent excess. We cannot attribute all of the mosaic residual to those pixels without reconstructing the pipeline masks and stacking.

[Masked profile fits](pixels.csv) discard pixels with any of the lower 24 flag bits set. Dither 00 remains anomalous, so we excluded it entirely. With 0.08″ dispersion and 0.65″ fitting radius the other two Q1 estimates are 23.4 ± 10.2 and 1.4 ± 10.0 nJy. Their inverse variance mean is about 12 ± 7 nJy using only diagonal RMS errors. Gaussian profiles approximate unresolved light. These values omit registration, background and shape uncertainty. No persistent separate optical host is established. The VIS issue cannot explain the repeated MUSE line in October 2025.

## Other archives and reproduction

[ESO, HST, Gemini, NED and SIMBAD](requests.csv) yielded no separate corroborating spectrum at the position. The [corrected MAST search](cone.csv) returned photometric products. The nearest [NED](ned.csv) and [SIMBAD](simbad.csv) entries are over 4″ away. [Gemini](gemini.csv) has four science spectra in this field. Under the recorded mask geometry the [minimum clearance](coverage.csv) on mask 15 is 5.89″ allowing for half the slit diagonal, slit offset and 0.64″ of pointing offset. [Mask 16](masks.csv) could not be retrieved. The [acquisition images](acquisitions.csv) cover selected windows. They do not establish that a slit covers 379. The wildcard results in [the retry log](additional.csv) are unrelated general listings and are excluded.

Run python audit379.py in the project environment for the local checks. From this folder the archive scripts are archive.py, eso.py, masks.py, acq.py and more.py. Use loaddeep.py to initialize the earlier relative-path imports, then measure.py, compare.py, velocity.py and host.py. The latter two need the original local survey data. visits379.py and persistent.py retrieve and measure visit cutouts. For the exposure inventory, query ESA TAP with SELECT TOP 50 * FROM q1.calibrated_frame WHERE observation_id IN ('3607') and repeat with dr1. The unquoted ID in frames379.py failed. Use [Q1](q1fr.csv) and [DR1](dr1fr.csv) metadata with detector.py, strips.py, reprocess.py, reject.py and evidencepage.py. The FITS ranges use verified extension names and image dimensions. The saved arrays are compact extracts. [Checksums](saved.sha256) protect the local inputs.
