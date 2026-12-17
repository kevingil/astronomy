# SPT northeast · peak 89

**[Updated identification check](../../spt-ne/perimeter/priority/field/epochs/)** · Euclid Q1 contains separate detections of 242, 84 and 89. Earlier reports describe the search before the frame catalogs were inspected. Prior spectroscopy remains a separate question.

[One-page brief](peak89.pdf) · [Parent study](../) · [Offline checks](check.py)

**Compact, slightly extended optical light. A stellar redshift near 0.431 is plausible. No confirmed new object.** Peak 89 is a local search label at ICRS 62.814962°, −48.313324°. The original peak position is the center of a VIS pixel. The fitted optical center is about 0.04″ west and 0.03″ south. All tests below are follow-up on previously inspected images and spectra.

## Shape

| Fit radius | DR1 VIS width | Widest injected star | Widest injected local model |
|---|---:|---:|---:|
| 0.5″ | 0.217″ | 0.194″ | 0.194″ |
| 0.6″ | 0.223″ | 0.199″ | 0.200″ |
| 0.7″ | 0.229″ | 0.203″ | 0.204″ |

Widths are geometric means of the two elliptical Gaussian FWHM axes after fitting a quadratic background. [Three Gaia-linked stars](injections.csv) were scaled to the target flux on 45 overlapping positions at the same projected distance from galaxy 22, avoiding known peaks by at least 1.1″. The Q1 reduction also separates target and controls. It shares imaging with DR1. In [Y, J and H](imaging.csv) only two suitable stars were used because the third has nearby infrared light. There is no consistent infrared separation. Fluxes are fitted core estimates sensitive to aperture and background.

[The four nearest VIS point-spread models](psfnear.csv) are 4.3–10.4″ away in the [DR1 deep tile](psf-data.csv). The [injection test](psf-test.csv) shifts each stamp to the measured subpixel phase and uses every fourth control site. Closely spaced sites, shared photons and models make the trials correlated. No false-positive rate follows from counting them.

The [direct fits](profiles.csv) convolve the local model with an elliptical Gaussian, elliptical exponential, two points or one point. The smooth profiles give smaller residual sums of squares than either point hypothesis in all 12 combinations. For the Gaussian the median intrinsic major and minor half-light radii are 0.051″ and 0.046″. For the exponential they are 0.047″ and 0.042″. The control stars also show fitted major radii up to 0.028″. A slight extension is favored. The precise profile, possible complexity below the angular resolution, color-dependent optics and background errors limit interpretation. These fits do not establish a galaxy classification.

## Stellar distance test

* The original [broad repeat test](../absorb.md) failed. The new [MUSE model](continuum.py) jointly fits 11 centers within and around a 3.3″ extraction region using a Moffat profile and extended components for galaxies 22 and 41. It fits [offset and effective width](alignment.csv) separately in each 225 Å slice and block. Mode 0 is the base fit. Mode 1 allows asymmetric outer light in 22 and 41. Mode 2 adds smooth light along the gas plume. Amplitudes are free to change sign. The [binned flux estimates](sed.csv) assume the MUSE flux scale of 10⁻²⁰ erg s⁻¹ cm⁻² Å⁻¹ per pixel of sky. The model partitions extended light imperfectly.
* [Combined absorption fits](stellar.csv) with SDSS 023 and 024 favor z = 0.4312–0.4314 in all three models. The strong neighboring controls give about 0.4256 and 0.4294. The 0.1–0.8 search still does not repeat for peak 89 in both observing groups. For example, the base model with 023 gives 0.1936 then 0.5308. The local peak near 0.431 in both groups motivated additional tests. The fitted [oxygen and Hβ velocities](compact.csv) differ by more than 120 km/s in the three combined fits. The column amp is the height parameter divided by the robust scatter of the side channels. Several widths reach the fit bounds. The measurements cannot isolate a stellar redshift from gas alone.
* The [six-interval test](rivals.csv) compares 023 after projecting out a fourth-degree polynomial and templates at 0.4256 and 0.4294 in each interval. Weights use the smoothed block differences. Intervals beyond template coverage drop out at higher trial redshifts. The [base fit](scan.csv) over 0.30–0.60 peaks at 0.4314 early and 0.4310 later. In the alternative spatial models the best early or later peak can move to 0.4792 or 0.3168. The combined blue intervals prefer 0.3974 and the red intervals 0.4314 for the base fit. Contrast uses the scaled median absolute deviation over redshifts. It is descriptive and uncorrected for selection.
* At z = 0.4312 the **conditional** Planck18 luminosity distance is 2.448 Gpc and the scale is 5.794 kpc per arcsecond. No independent distance follows from the plume or these exploratory tests.

![Localization of absorption in MUSE](maps.png)

The maps [apply the spectral weights](spatial.py) at 0.4314 to spatial pixels first, without fixing a compact source at 89. Red means positive template contrast after subtracting broader spatial smoothing (0.25″ and 0.8″ Gaussian dispersions). The range is ±4 robust local scatter units. Each panel is scaled separately. The [local maxima](maps.csv) are searched within 0.75″. In the four intervals above 6000 Å the maxima are within 0.23″ of peak 89 in each group. In the calcium region they are displaced by 0.54″ and 0.70″. Galaxy 2 to the north has a much stronger match near this same redshift. Peak 78, which has independent evidence of another redshift, also shows red contrast. Projection and template ambiguity remain relevant. See [individual interval contributions](windows.csv).

## Recognition and overlap

The nearest [catalog center](nearby.csv) in the [18″ checks](requests.csv) is 1.452″ away. In [Q1](field-q1.csv) and [DR1 wide](field-wide_survey.csv) the three nearest Euclid sources within 5.4″ share a parent ID within each release. The nearest one's Kron aperture is much larger than the offset. This does not tell us which pixels were assigned to which child. The [deep table](field-deep_survey.csv) has one center in this cone. Spatial queries on Euclid spectroscopy [failed](footprints.csv), including a [rectangular retry](rectangles.csv). [Querying object IDs](associations.csv) instead returned [four spectra file associations](field-files.csv), all attached to neighbors. Their redshifts cannot be attributed to peak 89.

Applying the [published image registration](../../spt-ne/carbon/priority.md) places the peak on a visible compact feature near [pixel 1023, 471](figure.csv) of Euclid Collaboration, Bergamini et al. [Fig. 8a](https://arxiv.org/pdf/2503.15330#page=10). There is no obvious colored marking at that pixel. Neither an unmarked image nor the catalog separation establishes discovery priority. Independent, spatially resolved stellar spectroscopy and a more complete identification search would be needed.

## Independent instrument coverage

[Archive and mask checks](gemini.md) found no usable independent spectrum of 89.

## Reproduction

Run `python check.py` for the offline report checks. To regenerate, use the project environment, the parent study's northeast cubes and mosaics, and the [two cached SDSS spectra](../templates.csv). From this directory run catalogue.py, footprints.py, associations.py, psf.py and profiles.py with public archive access. The paper.py comparison uses the rendered page prepared in the linked registration procedure. Run injections.py, continuum.py, stellar.py, spatial.py, diagnostics.py, rivals.py and brief.py. Spectroscopic data come from the same four ESO blocks as the parent study. The last two share an observing date. None of these analyses add a new exposure.
