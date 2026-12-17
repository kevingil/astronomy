# Euclid detected all three SPT northeast peaks before this search

[Updated overview](../../../../../deblend/segments/candidates.pdf) · [Q1 matches](q1-hits.csv) · [Direct archive requests and checksums](q1-scan.csv) · [Shape measurements](axes.csv) · [Audit](check.py)

**Remove peaks 242, 84 and 89 from the list of potentially first optical detections.** The absence of separate entries in a final merged catalog obscured earlier detections. In a single [Euclid Q1 VIS catalog](https://eas.esac.esa.int/sas-dd/data?TAPCLIENT=ASTROQUERY&RELEASE=q1&FILE_NAME=EUC_VIS_SWL-CAT-003607-00-1-0000000__20241016T234235.448549Z.fits&RETRIEVAL_TYPE=FILE), the extraction software recorded all three and the brighter neighbor of 242 separately. The records do not establish spectroscopy, physical classification, publication priority for an interpretation or any particular human recognition.

## The decisive entries

Q1 observation 3607, frame 00-1, detector 3-6.E, FITS extension index 138 counting the primary as zero. The [archive metadata](early.csv) give a product creation date of 16 October 2024. This is distinct from the observation and public release dates. The numbers below are local to that detector and file. Offsets use ALPHA_J2000 and DELTA_J2000, relative to the earlier fitted or selected positions.

| Peak | NUMBER | RA (°) | Dec (°) | Offset | FLAGS | SNR_WIN |
|---|---:|---:|---:|---:|---:|---:|
| 242 | 3648 | 62.80318580 | −48.31679063 | 0.029″ | 3 | 91.9 |
| Brighter neighbor 236 | 3647 | 62.80337834 | −48.31696430 | 0.009″ | 3 | 183.6 |
| 84 | 3659 | 62.80413592 | −48.31713107 | 0.022″ | 0 | 11.0 |
| 89 | 2029 | 62.81496608 | −48.31332197 | 0.012″ | 1 | 21.7 |

Nonzero [extraction flags](https://sextractor.readthedocs.io/en/latest/Flagging.html) call for caution about neighboring light and deblending. SNR_WIN is the catalog field. The flag on 242 is consistent with splitting a blend. Windowed coordinates can differ, especially on 84. The [three complete Q1 tables](q1-scan.csv) include 144 source extensions each. Two frames separate the 242 and 236 peaks. The third has one source near 236. [The nearest detections](earlier.csv) within 0.25″ occur in two frames for 84 and three for 89. A second read using Astropy, with the same file hashes and 2,343 [local rows](q1-field.csv), reproduces the selected coordinates exactly.

In DR1 we found [75 intersecting footprints](overlap.csv) from 306 VIS frame and stack files. We inspected the **12 stacks** and used Q1 for the individual frame test. The 63 DR1 calibration frame catalogs were not exhaustively searched. All 12 stacks contain two distinct entries, one within 0.032″ of 242 and another within 0.024″ of 236. The [first stack](entries-0.csv) gives entries 349357 and 350183. See also the [other stacks](entries-1.csv) and [3999 retry](entries-2.csv). A truncated FITS header in the initial pass on 3999 required a larger header buffer. An independent decode of [selected rows](nearby-0.csv) and [additional ranges](nearby-1.csv) matches all 24 coordinates. Stack 3190 also gives number 3509 at 0.035″ from 84. The ranges around the pair establish positive matches. They do not provide a complete sample for 89. Release products can reuse exposures.

## What remains scientifically useful

The [earlier spectroscopic measurements](../../evidence.pdf) distinguish 242 at z ≈ 0.32047 from 236 at z ≈ 0.4240. For 84 the emission redshift is about 0.41259. An optical detection does not settle [the stellar redshift of 89](../../../../../deblend/peak89/).

We tested [11 separate VIS images](vis.csv) with disjoint observation lists, ten deep visits plus the wide survey. The original deep mosaic shares observations with the visits and was excluded. The wide survey uses a different observation list even from that mosaic. All [121 comparisons](shapes.csv) favor a resolved exponential over a point at 242. Every fit converged away from its bounds. Each exponential has positive flux and lies within 0.013″ of 242. The maximum residual sum of squares relative to the point model is 0.629. Each image was fitted with all eleven [local blur kernels](psf.csv) because assigning a unique kernel to each visit from the archive positions was ambiguous. These are sensitivity checks on 11 images. They do not represent 121 observations.

The [image medians](axes.csv) give half-light semiaxes of 0.114–0.121″ and 0.067–0.081″ (about 0.55–0.58 and 0.32–0.39 projected kpc using Planck18). Position angles range from 63° to 89° east of north to the nearest degree. These spans describe variation across images. They are not confidence intervals. A compact, elongated core is supported. Galaxy type and rotation remain uncertain.

## Applying the new filter

For the earlier [secondary peak search](../../../../../deblend/segments/), 12 of 54 northeast positions with repeating lines have a Q1 source within 0.25″ in at least one of these frames. Ten have matches in at least two. This exploratory radius is for screening only. Five of the ten spatially localized positions have a close match. Three others trace the previously measured rotating disk, one is in the 60/80 pair, and the last is a reflection residual near an NSC entry. No additional isolated galaxy emerges. Unmatched positions can fall in detector gaps or below the detection limit.

## Reproduce

Run python check.py here with the local tables. The [protocol](protocol.md) and [hashes](protocol.sha256) precede the shape fits and individual source results. The Q1 follow-up and 0.25″ comparison are exploratory. Use the project environment and a separate working copy to repeat archive downloads. The setup scripts are retrieve_vis.py, tiles.py, sources.py, frames.py, priorframes.py and psfs.py. The IRSA frame path tried at the end of frames.py returned 404. Use the ESA release URLs from priorframes.py for the source tables. Run shape.py and summarize.py for the optical fits.

The stack passes were scan.py 0 1, scan.py 1 12 and scan.py 2 3, then verify_rows.py 0 1 and verify_rows.py 1 12. The corrected scan buffer is 256000 bytes. The first verification slice used 14500 rows on each side and a 7500000-byte transfer step. The later ones use 3600 and 7400000. The exact offsets are recorded in [ranges-0](ranges-0.csv) and [ranges-1](ranges-1.csv). Run first.py, q1.py, independent.py and overlap_test.py for the early release check. The Q1 source tables are fully scanned in memory. Only local rows are retained.
