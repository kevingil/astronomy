# What repeats inside a single Euclid detection?

**[Updated identification check](../../spt-ne/perimeter/priority/field/epochs/)** · Euclid Q1 contains separate detections of 242, 84 and 89. Earlier reports describe the search before the frame catalogs were inspected. Prior spectroscopy remains a separate question.

[Candidate overview](candidates.pdf) · [Peak 242 evidence](../../spt-ne/perimeter/priority/evidence.pdf) · [Earlier plume analysis](../) · [Search protocol](protocol.md) · [Reproducibility checks](check.py)

**Two earlier candidates reappear. No additional galaxy passes a separate identification and priority check.** This search used the deep Euclid DR1 segmentation maps to find light peaks that shared a catalog entry. A single segment can include much of a crowded field. Several apparent double detections trace one extended source.

| MUSE field | Positions tested | Secondary peaks | Positive trials there | Positive repeats | Reversed repeats / trials | Positions with positive repeats | Localized positions |
|---|---:|---:|---:|---:|---:|---:|---:|
| Northeast | 297 | 193 | 114 | 84 | 108 / 158 | 54 | 10 |
| Southwest | 275 | 175 | 20 | 10 | 8 / 14 | 7 | 3 |

Of 368 secondary positions, 343 are direct visible-light peaks and 25 are maxima after reflection subtraction. The [northeast](NE-results.csv) and [southwest](SW-results.csv) tests reused the original four MUSE blocks per field. We froze the new predictions before running the second pair of blocks. Earlier analyses had already inspected the data. The reversed patterns include negative residuals around strong lines. Counts are correlated across positions, signs and line families and do not estimate a false discovery rate.

The [94 positive repeats](triage.csv) were checked against continuum-subtracted line images independently of the neighbor subtraction. For [exploratory ranking](review.csv) the main line had to lie within 0.36″ in each pair of blocks and 0.28″ in the combined image. The supporting line had to lie within 0.38″ in the combined image. Both combined fits had to avoid their bounds and have fitted heights above 2.5 times the surrounding scatter. The snr1 and snr2 columns give these descriptive ratios. The 21 retained rows represent **13 positions**. See the [northeast](NE-maps.csv) and [southwest](SW-maps.csv) line centers.

![Six 6.9 arcsecond Euclid cutouts with fitted emission locations](sources.png)

Coordinates are arcseconds west and north of each test position. Cyan circles mark selected Euclid peaks, green crosses mark Legacy DR10 sources, and orange and white rings mark the first and second line centers. They often overlap. Ring radii are for display. Numbers in the images are local indices.

| Local indices | Assessment |
|---|---|
| NE 42, 245 | Recoveries of [western 242](../../spt-ne/perimeter/) at z ≈ 0.32047 and [84](../../spt-ne/blend84/) at z ≈ 0.41259. Both have earlier Euclid frame detections. |
| NE 60 | Two light peaks on the edge of a foreground disk. See the velocity test below. |
| NE 103, 134, 169 | Consistent with the [rotating disk](../annulus.csv) near z = 0.262. Their velocities span both sides of the systemic redshift. |
| NE 71, 88, 109 and SW 70, 148, 169 | A catalog position lies within 0.18″ in each case. No evidence here for a second object. |
| NE 538 | Reflection residual 0.45″ from the primary peak 144 and 0.32″ from an NSC center. No distinct second optical maximum established. |

NE 551 illustrates a rejected match. Its z ≈ 0.4246 line center misses the optical residual by about 0.50″ in each group. The optical position is within 0.09″ of Legacy DR10 0626m482-18465. Neither a new galaxy nor a distance to that residual follows.

## Two peaks on the edge of the disk

NE 60 and 80 are separated by 0.80″. Both extractions show lines near z = 0.409. The [two-position fits](pair.csv) compare [O III] 5007 and 4959, [O II], Hα and Hβ across four blocks. Each fit uses native pixels, local linear spectral backgrounds and a spatial plane. Each pair of circular profiles has the same width, varied from 0.25″ to 0.50″ in 0.025″ steps. The northern position is bluer for all 220 combinations. Choosing the lowest spatial residual for each block and line gives a median north-minus-south velocity of **−18.6 km/s**, ranging from −27.5 to −10.1 km/s. These settings share observations. This range is a sensitivity test.

The ratio of residual sums of squares for the best pair to a single free elliptical Gaussian ranges from 0.88 to 1.30 with median 1.09. The models have different flexibility. This comparison does not establish two separate galaxies. The velocity change could occur within one galaxy. Both NSC and Legacy DR10 already place light between these positions.

## Earlier coverage of peak 242

The [Roman program 1062 search](roman-summary.csv) returned 3,870 records. Every record had a polygon. For each one we subtracted the largest center-to-vertex angle from the separation of the center and 242. The smallest [conservative margin](roman-nearest.csv) was 3.18 arcminutes. These images miss the position. This says nothing about other programs or the brightness of 242.

The [catalog comparison](nearest.csv) covers the earlier candidates plus NE 60 and 80. A [SkyMapper-hosted search](survey1.csv) recovered the known DES source, a useful check after the empty VizieR response. The VISTA Hemisphere Survey DR6 source 473431605963 lies 0.891″ from 242 and 0.120″ from 236. CatWISE is almost equidistant. [Other SkyMapper queries](survey2.csv) include null results in several spectroscopic tables. The KiDS request timed out. A null result in a survey without demonstrated local coverage carries little weight.

The [Data Lab queries](survey3.csv) returned 123 DES Y6 Gold and 123 DELVE DR3 coadd rows in a 43.2″ radius. The same ID 1461198709 appears at identical positions in those tables and DES DR2, 0.709″ from 242 and 0.096″ from 236. Its [Gold photometric estimate](cone-y6_gold.csv) is 0.414. In DELVE DR2 the nearest of 177 entries is 11068300194604, 0.679″ from 242 and 0.127″ from 236. Its [photometric median](cone-photoz.csv) is 0.5 with no valid spectroscopic redshift. These products share imaging. The DECADE shear search returned no rows. The nearest DELVE DR2 entries are 2.03″ from candidate 84 and 1.44″ from 89. A separate identification of any of the three in these catalogs remains unestablished.

## Individual DECam measurements

[One-page overview](candidates.pdf) · [Individual centers](centroids.csv) · [Matched exposures](registered.csv) · [Comparison sources](comparison.csv)

For NSC DR2 source 171821_236 the [query by source ID](nsc-byid.csv) retrieved all 44 detections listed in its [object record](nsc-objects.csv). All were closer to 236 than 242. The nearest to 242 was 0.431″ away. The eight Y, nine z, ten i, eight r and nine g exposures all have zero catalog flags for this source. The earlier [direct position queries](nsc-query.csv) timed out. This test can only describe measurements assigned to the selected IDs. It cannot exclude an unassociated detection elsewhere in the archive.

We projected the position in arcseconds along the axis from 236 to 242. In each of the 19 g and i exposures, [18–50 other sources](ref-meas.csv) on the same detector supplied a median registration correction. We selected up to 51 unflagged objects including the blend within 0.042° of 242, ranked by separation, with at least five g and six i detections and i magnitude between 17 and 22. We excluded the blend and individual flagged measurements from the references. The corrected medians are +0.299″ in g and +0.103″ in i. All nine g centers project farther toward 242 than all ten i centers.

Repeating the measurement for each reference, omitting that reference from its own correction, gave differences from −0.117″ to +0.128″. Each had at least four matching exposures per band. The blend's **+0.196″** exceeds the whole comparison range and agrees in direction with the [Gemini evidence](../../spt-ne/perimeter/priority/). Different seeing, spectral colors, source morphologies and atmospheric refraction could influence these estimates. The axis and colors were selected after inspecting earlier data. The comparison establishes neither a formal significance nor discovery priority.

## Reproduction

Run python check.py here for offline checks. For regeneration use the project environment and cached science data, with this directory as the working directory. Keep the archived [manifest](freeze.sha256) and predictions intact. In a fresh copy with the maps and catalogs and no existing manifest, run python run.py early and python run.py late in order. Then run triage.py, localize.py, ranks.py, inspectsky.py and pair.py. The [Euclid retrieval](products.py) saves compressed segmentation labels and the map header. The observation and catalog records come from mast.py, roman.py, photometry.py, columns.py, cones.py, extra.py, datalab.py, south.py, byid.py and references.py. Use cross.py, centroids.py, register.py and overview.py for the final tables and figure. The public Data Lab query service succeeded after TAP timeouts. The failed requests in gold.py and detections.py add no exclusions.
