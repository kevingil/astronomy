# A compact emission feature near 7059 Å in SPT northeast

[Follow-up comparison](evidence/followup.pdf) · [Exposure and line checks](evidence/) · [One-page evidence report](signal.pdf) · [Initial protocol](protocol.md) · [Line follow-up](test.md) · [Earlier trial 225](../../surveys/ab/muse/ne-tests.csv) · [Audit](check.py)

**Trial 379 is a real candidate for follow-up. Its line identification, distance, morphology and novelty remain open.** This signal coincides within 0.09″ with our earlier internal trial 225. Both searches use the same MUSE observations. Count it once. The fitted position is approximately ICRS 62.817010°, −48.316846°, about 0.21″ west and 0.04″ north of the selected grid point. This number is local to the single-feature search.

## What repeats

The [first two blocks](../discover.csv) were taken on 25 and 30 October 2025. The [last two](../validate.csv) share 31 October. Each block contains a positive peak at the selected wavelength and position. The [free line fits](free.csv) to the two pairs of blocks give 7059.42 Å and 7059.32 Å in air, with integrated Gaussian fluxes of about 3.81 and 3.84 × 10⁻¹⁸ erg s⁻¹ cm⁻². The PSF extraction assumed a circular Gaussian with dispersion 0.35″ and a local plane. The difference between groups measures repeatability. It omits calibration, background and PSF uncertainty.

The [spatial fits](profile.csv) with a 1.25″ fitting radius give individual FWHM values from 0.61″ to 0.85″. The compact reference source at earlier joint peak 0 gives 0.77″ to 0.90″ in the neighboring continuum. These numbers do not establish intrinsic extension or a galaxy type. The [Euclid light estimates](light.csv) after subtracting a quadratic surface depend on the aperture. The position lies in the light of a foreground disk at z ≈ 0.262. A separate optical host has not been established. The rough background comparison is not a limiting magnitude.

## Testing the line identity

If the strongest line is [O III] 5007, the fitted air wavelength 7059.37 Å gives z ≈ 0.40994 after converting both wavelengths to vacuum. **Only under that assumption**, Planck18 gives a luminosity distance of 2.31 Gpc. The nearby z ≈ 0.409 complex, which includes earlier trial 224 about 7.75″ away, makes the assignment plausible. This could be a gas knot associated with that system. A separate galaxy and physical association are both unproven.

The [fixed-wavelength test](supports.csv) was set after looking at a preliminary aperture spectrum. It uses the four registered native data blocks, fitting a plane and a circular profile spatially, then a linear continuum and a 1.3 Å dispersion spectral template. We used equal components for the [O II] template. The [joint score](joint.csv) exceeded all but three of 432 comparison positions in each group. These are descriptive ranks over correlated, unmasked positions. The individual requirement failed. Only Hβ exceeded three robust control scatters, with [O III] 4959 at 2.77, [O II] at 2.72 and Hα at 1.57. Three supporting features were required. The measured strong-to-weak oxygen flux ratio of 4.18 is uncertain. The [free profiles](free.csv) sometimes reach width bounds. The weak line images also have unstable centers. The measured Hα and Hβ fluxes do not give a reliable Balmer decrement.

Interpreting the main peak as [O II] at z ≈ 0.894 gives a [doublet model](alternate.csv) pinned to the minimum red-to-blue ratio 0.35. It improves on a single Gaussian in the early group and fits worse in the late group and combined spectrum. The data favor a single narrow peak overall. Other possible transitions including Lyα have not been excluded. See also the [earlier comparisons](../../surveys/ab/muse/ne-hypotheses.csv). An independent spectrum resolving [O III] 4959 at the same velocity and confirming Hβ or [O II] would materially change the assessment.

## Search accounting

| Stage | Positive | Reversed |
|---|---:|---:|
| [Frozen local maxima](trials.csv) after merging | 211 | 242 |
| [Repeats](results.csv) on the last night | 183 | 207 |

The test covered 17,663 sky positions. Positive and reversed responses repeat around real spectral lines and spatially extended structures. Their counts are not independent and the scores are not statistical significance levels. We applied both signs to selection and replication. Only positive repeats received the additional [association](review.csv) and [native image](native.csv) checks.

For these exploratory checks, 64 positive repeats lay over 1″ from the nearest compiled center in the earlier field table, DR11 primary list, Euclid deep merged list and Q1 frame sample. We flagged associations with a previously recovered optical-line hypothesis using the smallest sum of squared offsets scaled by 1.4″ and 4 Å and cuts of 2.3″ and 5.5 Å. Of the 64, 21 lacked such a match. We required positive integrated excess, local spectral contrast above 1.5, a smoothed positive maximum within 0.54″ and a converged Gaussian center within 0.52″ away from fit bounds. Only 379 passed [in three or more blocks](local.csv) among those 21. Earlier single-line trial 225 had no accepted multi-line redshift and was found separately by its coordinates. The first map pass encountered an edge cutout. The final 21-pixel cutouts are checked to fit on the array.

The Q1 frame table is about 3.6″ away at closest approach to the original grid point. We checked selected row ranges of 12 DR1 stack catalogs at the refined position. The nearest retained entry is 1.78″ away. [First requests](requests.csv) and [retries](retry.csv) record the ranges. See [measurements](stacks.csv) and [recovered rows](stack-retry.csv). These ranges are incomplete. Faint objects can be missing or blended. The search does not establish priority.

## Reproduction

Run python check.py for offline verification. In a separate fresh analysis directory with the original input paths and no saved freeze.sha256, use python single.py 0 then python single.py 2. The code verifies raw science hashes on load. The full laser interval can give a zero scatter warning during group normalization. Masked scores are subsequently set to zero. No retained trial falls in the mask. Run assign.py, native.py, feature.py, companions.py, shape.py, alternatives.py, context.py and page.py. The [initial manifest](freeze.sha256) and [follow-up manifest](prior-test.sha256) preserve the separate stages. The remaining files include [local spectra](spectra.npz), [projected line images and controls](compact.npz) and [wider maps](field.npz). Live ESA checks use stacks.py and retry.py with the earlier [frame index](../perimeter/priority/field/epochs/).
