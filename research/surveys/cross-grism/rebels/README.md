# Two emission peaks south of REBELS-25

[Fixed predictions](trials.csv) · [Repeat scores](results.csv) · [Second program](follow.csv) · [Position checks](matches.csv) · [Joint fits](joint.csv) · [Replay](replay.md)

**A close pair of oxygen candidates merits further investigation.** The northern peak, trial 3, appears separate from a brighter southern concentration in Webb spectra and images. It failed one fixed test in the second program. It might be a knot in the same galaxy. The stellar shape, identity as a distinct object and priority remain open.

![Spectra in the two grism directions and later visit](native.png)

Orange marks the northern peak and cyan the southern one. Rows show median detector cutouts from eight exposures each. Red denotes positive residuals. Horizontal offsets follow dispersion in detector pixels. In the middle row the separation is almost perpendicular to dispersion. In the top and bottom rows the same spatial offset projects mostly along the dispersion axis and can be mistaken for a velocity shift. The third row was taken 17 days later on a different set of pixels.

## Position and possible distance

The [two-component fits](centers.csv) use the brighter [O III] line and both dispersion directions of program 6036. The joint solution simultaneously fits position and wavelength. The residuals test internal consistency. They omit systematic errors from the wavelength solution, direct-image astrometry, spatial structure and blending.

| Quantity | Northern peak, trial 3 | Southern peak, trial 0 |
|---|---:|---:|
| ICRS RA, Dec in degrees | 150.136494, +1.731686 | 150.136468, +1.731561 |
| Observed wavelength | 4.04387 µm | 4.04369 µm |
| If [O III] 5008 | z ≈ 7.0744 | z ≈ 7.0741 |
| First and second 6036 fits | 7.07442, 7.07445 | 7.07424, 7.07393 |
| Nearest pipeline entry to search grid | 0.334″, F444W 663 | 0.055″, F200W 888 |

The two search positions are 0.460″ apart, about 2.44 projected kpc under this interpretation. A detector pixel corresponds to roughly 0.002 in redshift, larger than the difference between the two fits. The [reference-slit comparison](calibration.csv) differs from the archive wavelengths by about 0.39 nm. The alignment and line fits are exploratory. The printed digits permit matching the measurements.

At z ≈ 7.074, [Planck18](scale.csv) gives a luminosity distance of about **71.35 Gpc**, a comoving radial distance of **8.84 Gpc** and a lookback time of **13.04 billion years**. These are conditional distances for the emitting gas. The small difference between the two fitted redshifts cannot establish that they are separate galaxies, a bound pair or a single system. The nearby survey target REBELS-25 lies at a different redshift.

## What replicated

We searched 4.04–4.28 µm without selecting direct-image sources. The [protocol](protocol.md) required a two-line match in both dispersion directions. Of 11 positive and one negative trials, nine positive and one negative repeated. Five repeating positive trials also had all predicted lines within the common geometric coverage of 24 exposures. Only trial 4 passed the full third test. This lies at the known REBELS-25 system, close to F410M entry 764. Multiple aliases around another cataloged source illustrate the risk of relying on pattern scores alone.

| Fixed test for trial 3 | 5008 | 4960 | Hβ |
|---|---:|---:|---:|
| 6036 discovery row | 14.27 | 3.00 | 2.17 |
| 6036 discovery column | 9.64 | 3.42 | 0.72 |
| 6036 reserved row | 13.74 | 3.05 | 1.90 |
| 6036 reserved column | 9.58 | 2.97 | 0.70 |
| 6480 first row group | 8.45 | 2.33 | 1.26 |
| 6480 last row group | 5.55 | −4.79 | 0.92 |

Scores are local filter responses. The two lines of oxygen and the additional hydrogen line have different strengths. The hydrogen prediction for the northern peak is weak. No calibrated global false-alarm probability is available.

The negative 4960 result is retained. In the final group, exposure 04101_00002 contains a [flagged jump](quality.csv) in the blue background window, 27.34 detector pixels from the prediction. Its maximum is 29.94 in native units, versus 0.10–0.18 for the corresponding windows of the other seven frames. This bright residual can bias the sideband subtraction. A [follow-up extraction](robust.csv) using median backgrounds and median stacking found positive 5008 values in [all 24 individual apertures](native.csv) for trial 3. Its 4960 contrasts were 2.94, 1.44 and 1.64 in the three groups of eight. Hβ contrasts were −0.05, −0.03 and 1.26. These are sensitive to neighboring flux and the choice of local controls. The follow-up cannot turn the failed fixed test into independent confirmation.

## Is there a separate resolved galaxy?

![Native imaging around the pair](shape.png)

The two rows show programs 6036 and 6480. Circles indicate the [fitted peaks](shape.csv) when their fitted height exceeds two local pixel scatters. The fits use two positive elliptical Gaussians and a plane. A circle in a noisy band is not itself a detection. F410M and F444W include the redshifted oxygen lines.

| Northern peak | Apparent FWHM | Median compact reference | Injections as large by area |
|---|---:|---:|---:|
| F200W, 6036 | 0.094″ × 0.074″ | 0.077″ × 0.074″ | 71 / 320 |
| F410M, 6036 | 0.192″ × 0.175″ | 0.158″ × 0.148″ | 0 / 156 |
| F444W, 6480 | 0.212″ × 0.161″ | 0.165″ × 0.156″ | 7 / 156 |

The [comparison set](psf.csv) contains 35 compact cutouts across six bands and programs. Stellar identity is unverified. The [injections](injections.csv) put empirical profiles at the observed pixel phase with the fitted southern neighbor added in nearby background patches. Reference positions overlap and the model of the neighbor is approximate. Zero exceedances cannot be read as zero false-alarm probability. The oxygen-bearing images support an extended light distribution. F200W gives no secure stellar size. The two programs have nearly the same roll angle. A separate stellar system requires stronger evidence.

![Other trial positions](stamp.png)

In the lower rows trial 9 overlaps elongated foreground light. Trial 10 failed the reserved 4960 prediction in the column data. No separate galaxy is established there.

## Prior identification

The eight Webb catalog subsets from [6036](catalog.csv) and [6480](second-cat.csv) place the nearest long-wavelength entries between the two peaks, consistent with a blend. Eight of ten [Hubble catalog requests](hst.csv) returned data and none of those entries is within 3″ of trial 3. The remaining two returned HTTP 404. The [ALMA footprint query](alma-query.csv) returned no science cubes at this position. [NED and SIMBAD](prior.csv), [paper searches](papers.csv), [additional searches](extra-papers.csv) and the [REBELS-25 study](https://arxiv.org/abs/2608.25982) gave no clear identification of the northern component. The latter study concerns the known z ≈ 7.31 galaxy.

A SkyDex default-branch and pull-request search on 17 December 2026 used REBELS-25, UVISTA-Y-003, jw06036 and 150.13649. A wider 150.1364 code search returned positions at other declinations at revision 3cfb0fd. These checks cannot establish novelty. An object-level check with the program 6036 and 6480 science catalogs remains necessary. A spatially resolved spectrum of both peaks with reliable Hβ, and deeper line-free imaging, could distinguish a companion from a knot.

### How the public pipeline grouped the pair

The [segmentation maps](segments.csv) assign the fitted northern and southern centers to **the same object** in both programs. In F410M both 5 × 5 pixel neighborhoods contain only label 422. In F444W all 25 southern and 18 of 25 northern pixels carry label 663. Thus both peaks fall inside pre-existing detections. The image segmentation alone cannot distinguish two galaxies from two bright regions within one.

Neither long-wavelength label appears among the source IDs in the corresponding [three combined spectrum products](extracted.csv). There are eight extraction extensions apiece. Some coordinates are missing. The table's distances come from joining IDs to the local long-wavelength catalog subsets, so they are conditional on that correspondence. A missing extraction does not confer novelty. The [byte ranges](extracted-inputs.csv) cover the complete products. [Additional program searches](program-queries.csv) including proposal descriptions and [publication records](program-records.csv) did not identify a component-level catalog for this pair. One Crossref query was rate limited.

### Light at the gas positions

[Fixed-aperture measurements and images](continuum.md) show a northern F200W counterpart in both programs. Its light profile is consistent with the compact comparisons. F150W does not repeat. These data leave open whether this is a separate galaxy.

[Simultaneous fits to both peaks](deblend.md) recover the northern weaker oxygen line most clearly in program 6036. Hβ remains inconclusive after masking detector jumps and fitting the southern neighbor.
