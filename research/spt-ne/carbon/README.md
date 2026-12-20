# SPT J0411 northeast · carbon trial 95

**Prior identification blocks a novelty claim.** [Euclid Figure 8a and the coordinate alignment](priority.md) place the gas peak and the feature 2″ northwest in a region marked by earlier lens inspectors.

**A candidate emission-line source at z ≈ 2.6627 coincides with a narrow optical feature.** The gas position differs from the brightest nearby continuum peak by about 0.39″. We find weaker emission along the northwestern feature. The data support a redshift for the gas. They do not yet establish a new, separate galaxy, a lens configuration or the intrinsic shape of the source.

![Optical feature and the angular distribution of the lines](angles.png)

Cyan circles mark the central measurement and the position 2″ northwest. The two dashed circles span 1.6″ to 2.4″. At 2″ the [combined line score](angles.csv) is highest at 45° west of north in **both** chronological halves. The same direction ranks first using the median of the three radii. The angle was chosen from the image after examining the line field. The 72 [directions](azimuth.md) overlap and cannot be treated as independent trials. Omitting C IV moves the early rank from first to fifth at 2″, with the later rank still first.

## What the spectra measure

The [discovery](../discover.csv) and [validation](../validate.csv) sets contain four MUSE products in total, with two raw exposures apiece. Two nights supplied the initial positions and wavelengths. Two separate blocks on the third night tested them. Previous searches used these data for other transitions. Trial numbers refer to this carbon search.

| Measured or inferred quantity | Result |
|---|---|
| [Gas position](position.csv), ICRS | 62.819737°, −48.315922° |
| Stronger C III] member, observed in air | ≈ 6981.7 Å |
| [Redshift](gas.csv) from that member | ≈ 2.6627 |
| Planck18 [luminosity distance](distance.csv) | ≈ 22.54 Gpc |
| Comoving radial distance | ≈ 6.15 Gpc |
| Lookback time | ≈ 11.34 billion years |
| Angular scale without correcting lensing | ≈ 8.14 kpc per arcsecond |

The redshift is the median of the four free 1907 line centroids. The coordinates are medians after local registration. Extra digits are for cross-matching. Model distances assume the line identification and the cosmology. A 1.25 Å spectral channel corresponds to about 0.00066 in redshift at C III]. Velocity structure, wavelength calibration, lensing and the choice of emission peak limit interpretation.

![Maps of the three selected lines and comparison wavelengths](sky.png)

The carbon pair and O III] 1666 have a localized excess in both halves. The prominent 5577.5 Å sky residual in the [wide spectrum](features.csv) has a different spatial pattern. The orange aperture marks the original grid prediction. [Map measurements](sky.csv) use the science cubes before applying the search filter.

| Line group | Predicted air wavelengths (Å) | Earlier / later contrast against spatial controls | Combined spatial controls at least as high | Combined wavelength controls at least as high |
|---|---|---:|---:|---:|
| C III] | 6981.68, 6989.19 | 7.97 / 8.91 | 0 / 432 | 0 / 176 |
| O III] | 6100.92 | 5.06 / 2.79 | 1 / 432 | 0 / 146 |
| C IV | 5669.03, 5678.47 | 4.16 / 3.39 | 0 / 432 | 5 / 137 |

The [follow-up apertures](controls.md) are centered 0.05″ west and 0.27″ south of the original grid position using the maps. The numbers are [local contrasts](controls.csv) in units of scaled median absolute deviation. C IV is weaker and especially sensitive to the choice of controls. Both components have positive fitted amplitudes in the initial [individual extractions](gas.csv), with unstable centroids. C IV had already been among the possible discovery lines. These ranks do not give a search-wide false alarm rate. The original [held-position test](results.csv) passed using C III] and O III] alone.

### Two-position extraction

![Original spectra fit jointly at the carbon peak and bright component](components.png)

Dashed lines show predicted air wavelengths at z = 2.6627. Both rows use the same fitted-amplitude scale. These are averages of the [four separate fits](component-spectra.csv) after a straight-line baseline for display. The two spatial profiles and a sloping background were fit together in each channel. The model fixes the source centers and uses a seeing estimate from local profiles. This is sensitive to the assumed shape and to leakage from neighboring light.

The [1907 and 1909 sum](compare.csv) is positive in all four blocks at the offset position, with local contrasts of 4.47, 3.93, 2.84 and 7.14. Corresponding bright-neighbor values are −0.59, −0.10, −0.22 and −0.77. These fitted amplitudes are anticorrelated. The fit supports emission offset from the bright component but cannot prove that the two belong to different galaxies.

A [separate absorption search](neighbor.md) did not recover a convincing redshift for the bright neighbor. The strongest [early solution](absorption.csv) near z = 0.853 fell from 3.49 to 0.89 on the later blocks. The early and late values near z = 0.9566 were 2.63 and 2.65, with weak Ca K and inconsistent Hγ. Neither the nearby galaxy redshift 0.431066 nor the imaging estimate 0.61982536 had scores above 1.2 in either half.

In a [narrow-profile check](alternatives.md) across all 173 repeats at their original grid positions, both trial 95 carbon peaks scored at least 2.88 in each half. The later O III] line scored just 1.45 there. The [northeast](alternatives.csv) and [adjacent](../../spt-core/carbon/alternatives.csv) tests include negative patterns with comparable or higher weakest-line scores. This is a reason to keep the detection provisional even though moving to the fitted position improves the signal.

## Separating the light from nearby objects

![Euclid VIS images and fitted residuals](light.png)

The cyan plus marks a bright component. The yellow circle marks the gas position. A fit to one elliptical Gaussian and local sky leaves positive VIS flux near the gas in [all six background and radius combinations](light.csv). The residual also includes imperfect subtraction around the bright component. Q1 and DR1 share inputs. They are not independent detections.

A [local alignment](registration.csv) using 25–29 reference peaks per block gives robust per-coordinate scatter of 0.025–0.050″. This measures relative registration scatter, excluding the gas centroid error. The four stronger carbon centroids are 0.29–0.40″ from the [bright VIS component](direct-fit.csv). The local continuum extracted from the same MUSE cubes differs from those centroids by 0.26–0.36″. This supports a real offset while leaving open a bright knot in the same host.

The [nearest entries](neighbors.csv) to the provisional gas aperture are NSC 171821_6086 at 0.27″, Legacy Surveys 0626m482-18890 at 0.34″ and DR11 0626m482-11013 at 0.42″. Those positions are closer to the bright component. The catalog photometric estimate near 0.62 for the Legacy object cannot assign it a secure redshift. Euclid MER −628193927483161091 lies 1.07″ away. [The image comparison](direct.png) shows substantial blending in the infrared.

![Profiles along and across the optical feature](extent.png)

Solid curves show fitted line amplitudes, with a dashed compact-source estimate from nearby continuum profiles. The first panel shows excess carbon signal on the northwest side. The [apertures](extent.csv) overlap. The [optical ridge](ridge.csv) is visible through the tested 2.6″, with the transverse maximum within 0.10″ of the chosen diagonal at all 12 VIS samples. These points are selected maxima. At the [2″ position](tail.csv) the combined spatial contrasts are 2.60 for C III], 2.56 for O III] and 1.73 for C IV. This supports a possible extended source. A separate secure redshift for the far end and an intrinsic size remain open.

## Selection and prior work

The [signed search](protocol.md) tested templates in the northeast and [adjacent pointing](../../spt-core/carbon/). It retained 237 and 85 [predictions](trials.csv) respectively. The 32 positive northeast repeats were accompanied by 107 negative repeats. The adjacent field gave 11 positive and 23 negative repeats. Bright spectra produce repeated structure of both signs.

The [native profile comparison](profiles.csv) fits a Gaussian of variable width and center versus a fixed-separation pair with a shared width, common shift and two signed-direction amplitudes constrained to be nonnegative. Both models include a sloping continuum. Only northeast 70 and 95 improve the scaled residual sum of squares by more than 5 in each half among positive repeats. One negative repeat in each field also does so. This diagnostic was chosen after selection. Trial 70 is consistent with the known z ≈ 0.1736 system. Hα at 7702.5 Å, Hβ at 5705 Å and the [S II] pair support that identification. [O II] around 7320 and 7330 Å and [O I] 6300 at the lower redshift offer alternatives to the inferred ultraviolet pattern.

A [fixed-redshift search](map.md) in both fields produced three additional positive positions and six negative ones. The [northeast spectra](location-spectra.png) and [adjacent spectra](../../spt-core/carbon/location-spectra.png) show the strongest narrow doublet at trial 95, grid (41, 63) after recentering by one pixel. The other positions do not give convincing evidence of another image. The search cannot rule out other images with shifted lines or much lower flux.

[Catalog requests](queries.csv), [alternative searches](alternate.csv) and [paper records](papers.csv) cover multiple aliases. The [published Euclid arc](https://arxiv.org/abs/2611.15891) is at a different position and z ≈ 1.771. [DES](https://arxiv.org/abs/2110.02418) identified this cluster as a lens candidate. Neither fact establishes priority for this component. NED places a galaxy at z = 0.431066 and a Chandra entry about 2.2″ from the aperture. The small MAST cone returned TESS products and GALEX records. The initial NED response was invalid. SIMBAD and VizieR requests encountered service errors, and OpenAlex rate limited the query. The [original field inventory](../../surveys/ab/catalog/requests.csv) includes successful larger cones.

On 17 December 2026, SkyDex code and pull request searches used 62.8197, 041116.7, 2.6627 and SPT-CLJ0411. Numeric matches at revision 933a858 were unrelated. This check cannot exclude alternate names, catalog blends, other publications or work outside the indexed repositories. A publication-level claim needs a fuller prior check and independent resolved spectroscopy of the bright component and the ridge.

[Replay and limitations](replay.md)

### Further coverage checks

The [archive cone](overlap.csv) returned four MUSE blocks and a [deep product](eso.csv) built from the same observations. The other ESO coverage is imaging and catalog data. The ALMA query returned no rows. [MAST](mast.csv) provided no Hubble or Webb image in the small cone.

The [Euclid imaging queries](deep.csv) returned ten entries in total across DR1 wide survey, deep survey, wide mode, deep mode and Q1. The closest [catalog center](euclid.csv) is 1.06″ from the refined gas position and 2.17″ from the northwestern aperture. Initial sky-coordinate queries against the DR1 spectral tables returned service errors. [Identifier queries](spectra-queries.csv) found [25 redshift hypotheses for five entries](redshifts.csv). None is within 0.14 of 2.6627. These are alternative fits to nearby sources. A corrected [file association query](spectra-files.csv) found [five DR1 entries](dr1-spectra.csv) and [four Q1 entries](q1-spectra.csv), all beyond 2.2″ from the gas. This provides no independent redshift measurement at the proposed source. The [literature search](literature.csv) lists 30 possible cluster references.
