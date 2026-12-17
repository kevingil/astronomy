---
name: emission-line-vet
description: Test faint sources in integral-field or slitless spectra using oxygen and hydrogen lines, continuum subtraction, independent exposures, blend checks and predicted gravitationally lensed images.
---

# Vet an emission-line source

For an existing shortlist, start with [finding-review](../finding-review/SKILL.md). Claim one related group, follow its recorded next test and return evidence to the coordinator. Keep the search footprint fixed.

Use this when a line could reveal a faint galaxy, a patch of gas, or multiple images of a background source. Report separately whether light repeats, the transition is identified, a specific object emitted it, the lens model works and the claim is new.

## Define the test

1. Record the input coordinates, astrometric frame, instrument, exposure IDs, wavelength convention, units, spectral resolution and sky masks. Trace each stack, catalog and extraction to the contributing exposures. Reserve a different observation for replication when possible.
2. For a prediction, freeze the positions, redshift range, masks, comparison sample, window widths and test statistic before opening validation data. For a blind search, preserve all tested positions, line widths and wavelengths, including negative peaks. Record changes as exploratory. Run blank and sign-reversed searches through the same selection and estimate false positives over the full trial set.
3. Keep a strict isolated sample and a separate queue of repeated peaks near catalog objects. Preserve all original flags. A catalog neighbor warrants a blend test. A missing counterpart requires a real depth measurement at a covered position.

## Isolate the light

- In a cube, fit a local continuum on both sides, excluding emission, absorption and sky residuals. Build a continuum-subtracted narrowband map and matched off-band controls with the same masks and effective resolution. Inspect native channel maps for hot pixels, negative troughs and subtraction artifacts. Record signed flux, uncertainty, masked fraction and the line-spread function. Calibrate correlated errors with blank apertures and injected lines.
- Use observed wavelength = rest wavelength × (1 + z) in vacuum. Convert an air axis first. The familiar [O III] 4959 and 5007 Å air lines are near 4960.3 and 5008.2 Å in vacuum. Predict the weaker line and Hβ or Hα at the same redshift. Fit both oxygen fluxes freely before checking the expected strong-to-weak integrated ratio near 2.98. A ratio imposed by the fit provides no independent evidence. Check whether a missing companion should be detectable at the measured noise and throughput.
- For an isolated possible Lyα line (1215.67 Å rest), compare a convolved asymmetric profile with the resolved or blended [O II] doublet and plausible lower-redshift alternatives. Test sky masks, covariance, continuum breaks and independent transitions. A single bright peak or broadband nondetection alone leaves the identification uncertain.
- Register each observation on unrelated continuum sources. Compare a neighbor-only fit with a joint fit including the proposed emitter, allowing for the point-spread function, wavelength shifts and astrometric error. Report when the extra peak disappears. Check whether the fitted centroid hits a bound or the search footprint clips a brighter neighbor. Repeat on a wider map that includes the catalog position and compare the centroid shift to the registration residuals. Separate gas in a known host from evidence for a new galaxy.

## Test a lens prediction

1. Start with a published mass model or explicitly label a model fitted after inspection. Record source families, predicted image positions and parities, permitted redshifts, missing images and coverage. Reserve an image or observation for prediction. Test spectra at every usable predicted position, including weak or masked ones.
2. In slitless data, project direct-image morphology onto each native 2D frame. Fit nearby traces, continuum, sky and contaminating orders jointly. Compare opposite dispersion directions or rolls when available. Remove one source template at a time and refit competitors. A coincident 1D peak can move to a different sky object when the dispersion reverses.
3. Compare common line wavelengths, resolved structure, parity and source-plane positions under a plausible lens potential. Allow for magnification, differential extinction and time delays. Test unrelated projections and physically distinct galaxies at similar redshift. For two source planes require distinct background redshifts beyond the deflector and a joint lens geometry that explains both families. Four images of one source count as one plane.

## Close the record

Preserve raw product identifiers, coordinates in each frame, an exposure overlap table, spectra, line and continuum maps, controls, uncertainties, alternative fits and a reproducible analysis. Search prior lens tables, object aliases, sky coordinates, spectra, papers and open submissions. Identify the smallest defensible contribution, such as recovery of a known line, a missing redshift or a newly associated image. Flag inaccessible checks. Never count a different reduction of the same exposure as new observing evidence.
