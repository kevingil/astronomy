# Track A · Webb checks for the two UDS fields

**Decision on 16 December 2026 — recover AS2UDS0116.0 as a known control.** The [blind ALMA search](../alma/) picked up a real, previously identified submillimeter galaxy. Its position, CO line and redshift all have precedents. Hold the outer emission feature for kinematic work. There is no evidence here for a separate new galaxy or an AGN.

![Registered NIRCam cutouts with continuum and line peaks](comparison.png)

The white cross marks the strongest smoothed 3 mm peak. Circles mark three 107 GHz maxima in the UDS16442 cube, including the weaker eastern feature on the left. Both panels show 4″ across, north up. The display uses an asinh stretch per filter. Circle sizes are arbitrary. Registration uses native archive WCS without a fitted correction.

## Identification and conflicting redshifts

* The 0.04″ and 0.14″ Gaussian searches return the same object 0.054″ apart. Their scores are 6.18 and 7.15 on correlated maps. [Catalog checks](matches.csv) find PRIMER-S 61783 at 0.049″ and 0.008″ respectively, and UKIDSS DR11 108121 at 0.037″ and 0.090″. Of the saved 20 positive and 20 negative continuum maxima, only these two match PRIMER within 0.2″. The 569 PRIMER-S rows inside 35″ imply a mean 0.148 sources per square arcsecond. Positions cluster and the peaks share data, so these counts are descriptive.
* The wider kernel peak at (34.333456599°, −5.218259878°) sets the origin of the Webb image and ancillary ALMA checks. It lies 0.046″ from an archival Band 3 pointing named AS2UDS0116.0 and 0.059″ from Band 7 U4-17519. In [eight 2017.1.01027.S maps](confirm.csv) the value interpolated at this position exceeds 10 times the local robust scatter in every window. These are correlated products. The individual AS2UDS0116.0 Band 3 archive maps from 2019.1.00337.S show little signal. A pointing name alone would be weak evidence.
* UKIDSS quotes z = 2.3855 and ASTRODEEP 54362 quotes 2.386. These might share an origin. Neither predicts the observed line as CO(3–2). [KAOSS](https://arxiv.org/abs/2612.08205) Table A1 ties Hα at z = 2.223 to this position with S/N 20 and FWHM 370 ± 20 km/s. A2 labels it star forming. A3 lists CO(3–2) at z = 2.222 and 0.70 ± 0.08 Jy km/s from Tadaki et al. (2023). See [table excerpts](kaoss.csv). The Hα redshift predicts CO at 107.290 GHz, between the 107.253 and 107.335 GHz maxima. The origin of the older catalog conflict remains unknown.
* [NIRCam apertures](apertures.csv) give 1.074 and 7.451 μJy at the cross in F200W and F444W. At the eastern line feature they give 0.217 and 0.568 μJy amid extended light. No isolated near-infrared source is apparent there. A separate neighbor to the southeast is ASTRODEEP 55072 with catalog z = 0.837. Aperture radius 0.18″, sky 0.4–0.65″, finite positive weights, 409 comparison apertures per band. Local scatter excludes systematic and deblending errors. No aperture or PSF correction was applied. Gas clumps, disk structure and interacting material require spatially resolved modeling.

## Scope and controls

[Catalog rows](catalog.csv) cover 35″ at each center. The [prior line predictions](predictions.csv) use nominal sky frequency ranges. For the pointing centers, even the quoted UKIDSS z values would place CO(3–2) outside those ranges. Identifying the observed transition requires additional evidence. ASTRODEEP may copy spectroscopic values into the photometric column. DJA best fits are provisional unless assessed with quality flags and spectra.

CADC coverage extends to 36″. We inspected 102 [science x1d products](x1d.csv) for 63 source designations. Neither continuum position lies in a listed MSA bounding polygon. The nearest x1d target is over 6.8″ away. The bounds in [matches](matches.csv) are permissive rectangles, including blank shutters marked with `_b`. They cannot establish transmission. Row indices in that file are zero based. The catalog and x1d tables have different footprints. Failed supplementary VizieR requests in [nearby](nearby.csv) supply no constraints.

[Fixed-window checks](line-checks.csv) at DJA z = 3.71098 for JWST 1215 source 4138 recover [O III] and Hα in prism and gratings with simple ratios above 5. For 4139 the checks are mixed. The ratios use a local median continuum and pipeline errors and omit pixel covariance. Neither source passes the [ALMA prior test](../alma/priors-controls.csv). The strongest positive trial for 4138 is weaker than a negative control. These are previously cataloged spectra.

## Reproduce

Run `python verify.py` here for the offline checks with the sibling ALMA tables. To regenerate, use Python 3.11+, NumPy, Astropy, requests, SciPy, Matplotlib and Poppler's `pdftotext`. Run each script in order after the [ALMA search](../alma/) has populated its CSVs. Network refreshes overwrite snapshots. Reprocessed data and new releases can change results.

```bash
for step in catalog radio predictions footprint extract lines match imaging cutouts nircam archive maps confirm kaoss
do
    python "$step.py" || exit 1
done
python verify.py
```

[Inputs](sources.csv) are hash checked, reusing the earlier MUSE cache where present. Allow additional storage on a fresh checkout. The MAST scripts read verified byte ranges from the large JWST mosaics. [ALMA coverage](archive-results.csv) includes metadata for unreleased products, which were excluded from all pixel checks. [Map inventory](maps.csv) retains only non-cube FITS links from public non-CONDOR programs. Pixel values are primary beam corrected. Local scatter is 1.4826 times the median absolute deviation in an annulus scaled to the major beam, with minimum radii of 2″ and 6″. The optional failed-query log can be refreshed with `nearby.py`.
