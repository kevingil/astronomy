# Two-night search around ACT J0414

[ACT 192 identification update](identity/) · Euclid Y and J support the visible source. No additional spectral line passed the spatial and two-night checks.

[One-page comparison](wide.pdf) · [Original protocol](protocol.md) · [Candidate table](late.csv) · [Earlier ACT detections](../../surveys/ab/catalog/ACT.md) · [Local verification](check.py)

**One additional emission candidate, wide trial 4.** The peak near 8566 Å repeats, but the weaker features do not yet establish a separate source with a secure redshift. Earlier trial 192 has a repeatable elongated optical image. Its distance still depends on identifying the two bright lines as [O II]. Neither case warrants a new-object claim.

## Search and controls

The [first date](early-input.csv) is 16 November 2025. The [second date](late-input.csv) is 24 November. Five MUSE products cover four blocks and eight distinct exposures. Two products share a block. These are observations of a known lens field with a previously inspected center. For each product we matched the continuum at 6900 Å against a wider [Euclid DR1 VIS image](vis.csv). The [registration](reg.csv) uses 22–39 retained [matches](matches.csv) per product with median residuals of 0.04–0.07″. Product 2 required a large correction of about −44 pixels in the second coordinate. The first run stopped on a shift limit and the next on a stamp crossing the edge. We checked the large shift by cross-correlation and matching individual sources and required both image stamps to fit.

We predicted two line patterns at five velocities each. At z = 0.71085 we selected on [O III] 5007 and tested [O III] 4959, Hβ and the [O II] doublet. At z = 1.14643 we selected on [O II] and checked [Ne III]. A local linear continuum and a Gaussian with 1.35 Å dispersion give spectral amplitudes. We subtracted a 1.15″ Gaussian smoothing from a 0.34″ smoothing and scaled maps by the median absolute deviation times 1.4826. The first product had about 75,000 valid 0.2″ pixels per line window. These pixels are correlated.

We [froze](frozen.sha256) the [first-date candidates](early.csv) before running the second date. The primary threshold was 4.5 initially and 4 later. A support transition had to clear 1.5 and 2.5 respectively. Later maps average products where at least three have valid data. One positive trial lacked usable later primary coverage. The sign multiplies all scores in the tables. Scores are local contrasts, with no correction for correlated searches.

| Primary | Sign | Selected | Later coverage | Repeated primary | With support |
|---|---:|---:|---:|---:|---:|
| [O III] | + | 5 | 5 | 2 | 2 |
| [O III] | − | 4 | 4 | 0 | 0 |
| [O II] | + | 11 | 10 | 3 | 0 |
| [O II] | − | 9 | 9 | 3 | 0 |

Wide trial 0 recovers the earlier trial 200 within 0.32″. Wide trial 17 recovers 192 within 0.12″. Trials 9 and 10 have extreme negative [individual pixels and fluxes](pixels.csv) near 7995–7996 Å in the affected products and reversed detections at the same sky positions. Their positive scores depend on the continuum window and one later exposure product each. We excluded them. The [nearest locations](nearest.csv) and [earlier detections](prior.csv) use angular distances to the selected grid positions.

## Trial 4 and earlier trial 200

Wide trial 4 is at ICRS 63.549936°, −46.208847°. At 8566 Å the early and late scores are 4.61 and 7.93. All four later product scores exceed 3.5. At 8484 Å they are 2.87 and 3.35 in the two date groups. [Spatial fits](centroids.csv) place the stronger peak within 0.18″ on both dates. The weaker line reaches spatial fit bounds on the second date. Its [free Gaussian fit](spectral.csv) reaches a width bound with a local plane. The ratio of the two fixed line fluxes depends on how bright foreground light is removed.

We [tested subtraction](optical.md) with spectra from 1.45–3.55″ around each aperture after normalizing by the median continuum on either side of the line. [Combined estimates](subtracted.csv) for 5007, 4959, Hβ and [O II] at 4 are 353, 169, 102 and 126 in units of 10⁻²⁰ erg s⁻¹ cm⁻². Their local contrasts are 8.09, 2.63, 1.78 and 1.32. The fitted 5007 center is within 0.05 Å of the trial 0 prediction. The [three supporting lines](ratios.csv) are individually within 0.7 local scatters of trial 0 scaled by the 5007 ratio of 0.243. Two of 83 controls exceed the combined support score. These results reuse the selection data. Large uncertainties permit many line ratios.

The two positions are 8.07″ apart. A [simple circular lens](lens.csv) would place two opposite images on a line through the lens center. Three plausible bright centers lie 1.27–3.47″ away from the line. This disfavours those circular models. We have not ruled out a more complex lens, unrelated sources or a companion. The [known lens field](https://arxiv.org/pdf/2503.15330v1#page=7) and nearby foreground emission preclude a priority inference from missing matches alone.

## Trial 192 and optical form

All 18 [elliptical Gaussian fits](light.csv) for wide trial 17 converge away from bounds. We used radii 0.55″, 0.75″ and 1.0″, with planar and quadratic backgrounds on the deep mosaic and two alternating groups of six and five [individual visit mosaics](retry.csv). The two visit groups give median widths of 0.41″ × 0.28″ and 0.45″ × 0.26″. The deep mosaic shares inputs. The optical center in the deep image is about 0.03″ from the combined doublet centroid. The three narrowest [compact reference peaks](refs.csv) have major widths 0.20–0.21″. The observed elongation is credible. Magnification, blending and instrumental blur prevent an intrinsic shape measurement. For trial 4 all 18 fits hit a bound or give zero amplitude. For trial 0 only five fits survive, so a distinct host is insecure.

The [freely fitted separation](split.csv) of 5.72 ± 0.57 Å agrees with the expected 5.97 Å. The error uses a local least-squares covariance and excludes systematics. The ratio of red to blue is about 1.19 with a local background. [Ne III] falls short on the second date at 1.93. Hγ was not repeatable in the [earlier search](../red-test.csv). A single resolved doublet is a useful hypothesis for z ≈ 1.1465. It does not meet this search's supporting-transition criterion.

## Catalog limits and reproducibility

We checked the [DR1 and Q1 catalogs](query.csv), the [four long Q1 VIS detector catalogs](exposures.csv) of observation 3622, and [nearby entries](close.csv). A frame can miss the position in a detector gap. The closest recovered entries are 1.62″ from trial 4 and 1.00″ from trial 17. DR1 visit catalog positions come as close as 1.21″ to trial 4. The preliminary Q1 mosaic metadata query and two [infrared queries](irlog.csv) failed. We used the archive table list to [query the correct infrared tables](ir-more.csv). There are no spectrum centers within 3″ of any of the three targets in those results. Positions alone do not measure slitless coverage. This is a partial priority search.

Run python check.py from this folder for the offline audit. Reproduction requires the original project environment. In a fresh output folder with the same relative paths, run register.py, catalog.py, qframes.py, scan.py both, nearest.py and frames.py. Run extract.py, fit.py, mosaic.py, again.py, foreground.py, stats.py, light.py, association.py, ir.py, ir_more.py and page.py for the follow-up. The local light code reads retry.csv, the complete visit table after two initial HTTP failures. The [profile plan](profiles.md) and [association plan](color.md) describe the later measurements. The first [archive replay](replay.csv) used identical URLs but returned different whole-file hashes. The scientific comparison uses independent.py to repeat selection, check the two-date score tables and compare every saved stamp array.

The [fresh retrieval](independent.csv) reproduced all 29 first-date selections, every tabulated later score and all saved stamp measurements within the tolerances in [the replay code](independent.py). [Verification hashes](repeated.sha256) record that run. It is a reproducibility check on the same observing dates.
