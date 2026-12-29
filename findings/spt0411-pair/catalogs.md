# What was already in the catalogs?

[Watch the video and check the distance calculation](README.md) · [Prior-work search and its limits](../../research/surveys/assessment/spt0411-pair/)

**Euclid had already recorded two spots of light.** They are 0.777″ apart on the sky. A galaxy can have two bright regions, and two distant galaxies can appear side by side. We used spectra to ask which explanation fits the light.

## How to identify the two spots

In [Euclid Q1 VIS observation 3607](../../research/spt-ne/perimeter/priority/field/epochs/q1-hits.csv), use frame `00-1`, detector `3-6.E`, extension 138 (zero-based). Search the [original FITS catalog](https://eas.esac.esa.int/sas-dd/data?TAPCLIENT=ASTROQUERY&RELEASE=q1&FILE_NAME=EUC_VIS_SWL-CAT-003607-00-1-0000000__20241016T234235.448549Z.fits&RETRIEVAL_TYPE=FILE) by `NUMBER`. Use each number once. The search extract includes the same rows around both target positions.

| Visible spot | Component | Truncated J2000 | NUMBER | RA (J2000, °) | Dec (J2000, °) | Our research label | Proposed interpretation |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| Fainter | `Euclid DR1 J041112.805-481900.99 NW` | `J041112.76-481900.4` | 3648 | 62.80318580 | −48.31679063 | 242 | Nearer galaxy if the gas at z ≈ 0.32046 belongs to it |
| Brighter | `Euclid DR1 J041112.805-481900.99 SE` | `J041112.81-481901.0` | 3647 | 62.80337834 | −48.31696430 | 236 | More distant galaxy with stellar absorption at z ≈ 0.4240 |

The `NUMBER` values identify detections within this detector file; both have extraction flags of 3, warning of overlapping light and a split during processing. Peak 3648 lies 0.777″ from 3647 at position angle 323.6° (0.46″ W, 0.63″ N), so we label the resolved components `NW` and `SE` relative to the published deep-survey merged entry `Euclid DR1 J041112.805-481900.99` and list their IAU-truncated J2000 coordinates (`JHHMMSS.ss±DDMMSS.s`; Euclid-precision truncated positions are `J041112.764-481900.44` and `J041112.810-481901.07`). We found no established individual proper names for the two proposed galaxies in the records reviewed. SPT-CL J0411−4819 identifies the galaxy cluster in this direction.

## Why the video shows one catalog entry

The gold outline marks the [Euclid DR1 deep merged entry](../../research/spt-ne/perimeter/priority/field/details-deep_survey.csv) **Euclid DR1 J041112.805-481900.99**, object `-628033555483169418`, segment `101284308016352`. The [wide survey](../../research/spt-ne/perimeter/priority/field/details-wide_survey.csv) calls its entry **Euclid DR1 J041112.804-481900.98**, object `-628033537483169384`. Both designations refer to combined light. Their slightly different coordinates reflect different measurements of its center.

| Earlier data | What the records show |
| --- | --- |
| 2MASS and Euclid NISP infrared images | [2MASS provides the wide view](README.md#video-credits). Euclid's H-band close-up shows one glow. The boundary over that image comes from the merged catalog. |
| [Gemini South GMOS images](../../research/spt-ne/perimeter/priority/centers.csv) | All seven stacks from 2011, 2012 and 2017 have one catalog detection within 1.5″, closer to the bright spot. |
| [Euclid VIS visible-light catalogs](../../research/spt-ne/perimeter/priority/field/epochs/) | Two of three Q1 frames and all 12 DR1 stacks checked list separate detections. The third Q1 frame lists one near the brighter spot. |
| [Euclid merged catalogs](../../research/spt-ne/perimeter/priority/field/labels.csv) | The two coordinates fall inside the same segment in every one of 13 Q1 and DR1 maps. Some reuse exposures. The [deep redshift estimates](../../research/spt-ne/perimeter/priority/phot-deep_survey.csv) near 0.340 and 0.421 are alternative fits to one record. Neither is assigned to a particular spot. |
| [DES, NOIRLab Source Catalog, Legacy Surveys and CatWISE](../../research/spt-ne/perimeter/catalog-distances.csv) | Nearby entries include DES `1461198709`, NSC `171821_236`, Legacy `0626m482-17572` and CatWISE `J041112.80-481900.6`. Proximity alone cannot assign these IDs to individual galaxies. The offsets in this table use our earlier fitted positions. |
| [SPT-GMOS, SIMBAD, NED and VizieR](../../research/surveys/assessment/spt0411-pair/#what-earlier-catalogs-recorded) | A published spectrum at z = 0.433097 belongs to a different source 6.805″ from the faint spot. The cluster redshift also cannot identify either spot. |
| [Euclid NISP spectra and other coverage](../../research/surveys/assessment/spt0411-pair/independent/) | Both infrared spectra target merged light near the bright spot. Neither independently verifies the faint galaxy's redshift. The other coverage checks found no usable independent spectrum isolating it. |

## What our analysis adds

The Very Large Telescope's MUSE instrument recorded spectra across this field in ESO programme `116.28YT.001`. We compared the two Euclid positions in [five gas features across four usable observing blocks](skydex/findings/code/spt0411-euclid-pair/). All 20 maps favor the faint spot. The bright spot's starlight consistently gives the higher redshift. At the faint spot the stellar fits disagree, so a spectrum separating its stars from its neighbor would be decisive.

**Our proposal is that two previously detected spots may be galaxies at very different distances.** If the gas belongs to the faint galaxy and cosmic expansion dominates both redshifts, the estimated separation today is about 1.2 billion light-years. We found no earlier assignment of both redshifts to these particular spots in the sources checked. Search coverage is incomplete, so priority remains open.
