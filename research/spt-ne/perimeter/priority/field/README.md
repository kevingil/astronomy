# How Euclid grouped the two galaxies

**[Updated identification check](epochs/)** · Euclid Q1 contains separate detections of 242, 84 and 89. Earlier reports describe the search before the frame catalogs were inspected. Prior spectroscopy remains a separate question.

[Secondary peaks in the two SPT fields](../../../../deblend/segments/) · 61 positions with repeat lines, 13 with localized emission. Includes the Roman footprint and southern catalog checks for peak 242.

[New measurements](update.pdf) · [Peak 242 report](../evidence.pdf) · [13 map tests](labels.csv) · [Map identifiers](secondary-dr1.csv) · [Observing groups](provenance.csv)

All 13 Euclid segmentation maps assign the same source identifier to both fitted light peaks within each map. These are ten DR1 deep visits, the DR1 deep and wide survey products, and Q1. The maps share exposures. Q1 and map 13182 have the same observation list. In the [deep survey map](seg-16553.fits) both peaks lie inside segment 101284308016352. All 2,232 pixels are accounted for. The other child of parent 1514 is a separate source to the north.

[The test](labels.py) projects both fixed ICRS coordinates into each FITS cutout using the supplied world coordinate system. It compares the nearest pixel labels with the catalog identifier and counts pixels matching that label. The area agrees exactly in all 13 products. Of 108 catalog center checks including the target, 107 match the predicted segmentation identifier. The one mismatch concerns another entry in map 13182. These maps directly establish a shared catalog footprint. Earlier recognition of the two sources by other authors remains possible.

The DR1 [deep morphology entry](morph-deep_survey.csv) gives its largest [merging response parameter](meta-mer_morphology_deep_survey.csv) to merger. Normalizing all four Dirichlet parameters gives a weight of 0.519 for merger and 0.362 for none. These describe the apparent shape of the combined image. They cannot establish an interaction between galaxies at different redshifts. The ten [visit photometric medians](phz_photo_z.csv) range from 0.33 to 0.39. None of 45 [spectroscopic alternatives](spectro_z_spe_galaxy_candidates.csv) for nine entries matches the foreground redshift within 0.01.

Run python labels.py here with the project environment to verify the archived [deep](segment-tests.csv) and [other](map-requests.csv) cutouts and regenerate the comparison. For fresh archive queries in a separate working copy use archives.py, visits.py, details.py, related.py and segments.py before labels.py. The ESA deep visits and wide survey were paired to maps by their observation lists. The Q1 map was retrieved with its Q1 tile 102021016. Failed auxiliary queries including MAST and ESASky provide no coverage exclusions. The [CADC search](archives.csv) returned zero rows for the selected collections.

## Earlier visual recognition

[One-page update](update.pdf) · [Verified source labels](labels.csv) · [Checks](check.py)

The [Q1 visual morphology catalog](https://doi.org/10.5281/zenodo.15106473) contains the **blended source** with object ID −628033586483169389, segmentation ID 102021016084992 and area 942 pixels. This matches the Q1 map above. We streamed the [full 380,111-row file](zoo-meta.csv) and verified the release MD5. The retained [1,778 tile entries](zoo-tile.csv) use the object coordinates in right_ascension and declination. The columns named ra and dec in the full release instead refer to the tile center.

The [nearest entry](zoo-near.csv) is 0.703″ from 242. Its largest Zoobot prediction is no disturbance (0.501), followed by merger (0.257). Among [412 other tile sources](zoo-controls.csv) with 700–1,200 pixels and segmentation magnitudes within 0.5 of the blend, 32 have merger scores this high or higher. This comparison is exploratory. The [Q1 release](https://arxiv.org/abs/2503.15310) reports model predictions rather than individual human votes. The authors warn that sources in this size range were below the main training area threshold. The different DR1 response above illustrates sensitivity to processing. Neither model assigns a separate position or redshift to the fainter galaxy.

| Public sample | Rows checked | Nearest to 242 | Interpretation |
|---|---:|---:|---|
| [Q1 Strong Lensing Discovery Engine](https://doi.org/10.5281/zenodo.15025832) | 2,584 | 49.75″ | [12 entries on this tile](lens-counts.csv). No candidate at the pair. |
| [Q1 bright low-redshift lenses](https://doi.org/10.5281/zenodo.19260200) | 72 | 1,326.79″ | Sparse selected sample. |
| [Q1 Golden Lenses](https://doi.org/10.5281/zenodo.23681178) | 95 | 165.05″ | Overlaps the larger lens sample. |
| [DR1 ECLIPSE](https://doi.org/10.5281/zenodo.19654904) | 26,662 | 7,367.93″ | All expert grades including rejected candidates. No nearby control entry. |
| [Q1 merger classifications](https://doi.org/10.5281/zenodo.17087034) | 563,683 | 7.05″ | The [redshift selection](https://arxiv.org/abs/2503.15317) begins at 0.5. Both measured redshifts lie below it. |

These [comparisons](cross.csv) address particular published lists. The extra [paper searches](pair-papers.csv), [text extracts](paper-text.csv), [supplementary papers](more-text.csv) and [DataCite records](releases.csv) have incomplete coverage. The [Roman release lookups](roman.csv) timed out. There is no inference about Roman coverage.

## Gas excitation and velocity

[Eight fits to nitrogen](nitrogen.csv) use a Gaussian and a tilted spatial background on line maps derived from two spectral windows in each of four MUSE blocks. [N II] 6583 lies 0.021–0.121″ from 242 and 0.825–0.924″ from 236 to the precision shown. This is an additional line on the same exposures.

The [24 measurements](ratios.csv) use radii of 0.6″ and 1.2″. The free fits come from the original analysis. The other two use local linear continua and fixed Gaussian profiles at z = 0.32047 within 9 or 12 Å of the predicted air wavelengths. Widths were informed by the original fits. The [same-wavelength controls](excitation.csv) use rings at 4, 6, 8 and 10″. No usable control was as strong in absolute flux as [N II]. Overlapping apertures and repeated fits are correlated.

Median log₁₀([N II] 6583/Hα) is −0.936 and median log₁₀([O III] 5007/Hβ) is 0.483. All 24 fits fall below the [Kauffmann et al. 2003](https://doi.org/10.1046/j.1365-2966.2003.07154.x) and [Kewley et al. 2001](https://doi.org/10.1086/321545) curves in the standard emission-line diagnostic diagram. **The gas is consistent with photoionization by young stars.** Stellar Balmer absorption, light from the neighbor, evolving line ratios with redshift, mixed ionization and sky residuals limit interpretation. No star formation rate or metallicity is claimed.

The [velocity protocol](gas.md) failed its sign requirement. In 0.6″ apertures the [O III] velocity differences were +4.66, −4.76, −6.04 and −5.80 km/s. Both principal lines change sign across blocks in both apertures. [Velocities](velocities.csv) and [injection controls](controls.csv) do not establish rotation. The first code run failed because nonfinite pixels outside the extraction entered zero-weighted matrix products. [The corrected implementation](gas_masked.py) zeros those unused pixels. The [manifest](gas.sha256) preserves both versions.

Run `python check.py` offline for the portable checks. Regenerate the physical diagnostics from the cached spectroscopy with gas_masked.py, excitation.py and nitrogen.py, then update.py for the figure. The catalog scripts are literature.py, zen.py, zoo.py, morphology.py, priority.py, more.py, records.py, cross.py and roman.py. These use live archives. Repeated searches can change. Source files remain at their original public links.
