# Faint X-ray sources observed more than once

## Preserve the detection test

Keep a manifest of archive URLs, data release, file checksums, observing modes, good times, aimpoints, roll angles and CCDs. Replay the published Level 2 count selection before changing it. Freeze a discovery position and count validation events in that aperture. A centroid fitted to all visits is useful for response calculations and sensitivity checks. Using it to select the confirmation photons spends the independence of the test.

With independent Poisson ON and OFF counts and a uniform local background, let α be the effective ON/OFF exposure-area ratio. Under background alone, condition on ON + OFF and use the upper binomial tail with probability α/(1+α). Verify exposure, bright neighbors and gradients before using this model. Test a larger background, matched blank positions, and removal of each contributing visit. Apply the actual peak and field trial factors. Keep a separate record of any later variability search.

## Separate motion on the detector from motion on the sky

For a disputed Chandra source, recover the sky aperture's path on the CCD from the aspect solution or estimate the path from events well outside the source region. Test whether measured chip pixel centers follow that path in time. Within each visit, shift the path by whole frames relative to the events and compare observed counts with shifted counts. Preserve gaps, chip identity and bad-pixel information. Document interpolation and wraparound. A lag test assumes time-stationary detector contamination unrelated to dither. It can miss pointing-synchronous artifacts. Use it as a diagnostic alongside the calibrated analysis.

Run [wavdetect](https://cxc.cfa.harvard.edu/ciao/ahelp/wavdetect.html) on separate visits or preselected groups. Repeat after shifting the grid by half a pixel. Record nearby peaks and any changes to extraction cells. Compare brightness in fixed apertures with exposure and PSF corrections. For a possible dip, list the nearest events on both sides of the aperture boundary and test plausible alternate centers and radii. These reruns reuse the same photons.

Validate a catalog service by recovering an existing entry with the same coordinate query. Check release dates and local coverage separately. A passing control verifies the query mechanism. It says nothing about completeness at the candidate location.

## Calibrate before interpreting a low visit

1. Retrieve Level 1 events, bias, filter, aspect, mask, housekeeping and parameter files from the archive. Run [chandra_repro](https://cxc.cfa.harvard.edu/ciao/ahelp/chandra_repro.html) in a clean output tree. Record CIAO, CALDB, gain, CTI, pixel adjustment, afterglow and grade settings. For a faint VFAINT observation check both cleaning settings. Avoid applying aggressive cleaning to piled-up data. Compare event times, energies, detector pixels and good-time membership across reductions.
2. Make an aspect histogram per CCD. With the corresponding bad pixels, mask and dead-area calibration, use [mkinstmap](https://cxc.cfa.harvard.edu/ciao/ahelp/mkinstmap.html) and mkexpmap at representative energies. Inspect the full dither track, aperture, background, chip edges and nearby sources. Test for particle flares and localized losses. Save map units and normalization.
3. Extract separate source and background spectra, ARFs and RMFs for each visit with [specextract](https://cxc.cfa.harvard.edu/ciao/ahelp/specextract.html). For an isolated point source use an unweighted response at a common sky position, including low and zero-count visits. Apply an energy-dependent PSF correction once, taking account of any aperture offset. Inspect BACKSCAL, exposure, PSF fraction, PI boundaries, and verify counts against an independent selection. Compare the uncorrected ARF with the exposure map divided by live time. Never multiply a folded response by an exposure map a second time.
4. Fit ungrouped or minimally grouped spectra using a Poisson likelihood. Model the background or use a suitable joint ON/OFF likelihood. Avoid unconstrained per-channel background estimates in empty bins. If fixing a faint background from local data, bracket its normalization and disclose that uncertainty. Fold each absorbed trial spectrum through each response. Compare common and separate normalizations, try a thermal alternative, profile the column density and report the observed band flux with interval convention. A likelihood difference between unrelated models has no automatic chi-square significance.
5. Condition on total counts to test a constant spectrum and flux across visits. Use expected source counts per unit flux as weights, including exposure, throughput, redistribution and aperture losses. Repeat within each chip and for plausible slopes, alternate apertures and backgrounds. Inspect same-chip controls. One event may be consistent with background. Quote a limit for that visit and keep the physical cause open.

## Reproduce a temporal diagnostic

Create a CSV with one row per independent exposure. These numbers are synthetic.

```csv
visit,on,response,background
A,4,4.0,0.12
B,1,1.0,0.03
C,5,5.0,0.15
```

Run `python scripts/visit_test.py visits.csv --draws 500000 --seed 42` from the skill directory. Use integer aperture counts before subtraction, positive expected source counts per common flux unit and the estimated background counts already scaled to the aperture. Do not supply rates as counts. Check that low throughput predicts fewer events in B.

The script fits one nonnegative source normalization by Poisson likelihood. Conditional on the total, it draws multinomial samples from the fitted expected fractions. It reports each lower tail, the chance of an equally extreme minimum lower tail anywhere among the supplied visits, and an omnibus likelihood-ratio deviance test. The two simulated probabilities use a plus-one correction. Their Monte Carlo errors are approximately √[p(1−p)/draws]. The visit index starts at zero. With nonzero background the fitted fractions are estimates. Spectral, calibration and background uncertainty require separate sensitivity tests.

Neither statistic corrects for choosing the object, comparing different time windows, bands, chips, apertures or other diagnostics. To claim survey-wide variability, simulate the whole selection or use genuinely new data with a prespecified test. Do not interpret a tail area as the probability that a dip is real.

## Test a periodic signal in sparse Chandra observations

* Use the orbit ephemeris for each observation and [axbary](https://cxc.cfa.harvard.edu/ciao/ahelp/axbary.html) at a common ICRS position. Verify the time origin, units, TDB, solar system reference, frame duration, exposure per frame and corrected good times for the source CCD. Retain the original files. Check photon membership and order before and after correction. A time saved to many decimal places still has the detector's frame resolution.
* Define the frequency range, oversampling and coherence assumptions before examining peaks. A constant frequency over a long span is sensitive to binary motion, spin evolution and phase changes. Inspect frame aliases, dither harmonics, gaps and effective area changes. Check a fast search by direct phase summation at the reported peak and a sample of other frequencies.
* Simulate the maximum statistic over the entire grid under a justified null. Preserve the exposure window, frame integration, visit counts and background. Condition on per-visit counts if the question concerns modulation within visits. Include any extra choices of aperture, band or harmonic in the trial accounting. Report the number of draws and Monte Carlo error.
* Inject signals before quantizing arrival times to detector frames. Vary period, phase, fractional amplitude and pulse width. Distinguish recovery at the input frequency from a noise peak elsewhere. Report the pulse shapes for which the data have useful power. Follow up a candidate on independent photons.

## Test spectral alternatives

Compare plausible spectral families folded through the same per-visit responses, aperture corrections and background model. For a collisionally ionized plasma record the atomic database, abundance scale, temperature grid, redshift and absorption assumptions. Refit each family on simulated data. Check temperatures away from the optimum and allow for mixtures. A solution at the grid boundary or a preference that vanishes with one additional component is weak evidence for a physical class. A power-law continuum alone provides no absolute luminosity or distance.

## Multiwavelength checks

Use forced photometry and empirical control positions with comparable depth and crowding. For infrared blends compare fixed neighbor models, free amplitudes, shifted centroids and alternate position priors. Calibrate native image units against the same survey release. A positive residual offset by several arcseconds can be part of a blend. For radio maps verify Jy/beam, beam size, epoch, WCS, local robust noise and field-source flux ratios. Exclude suspect epochs pending calibration. Two products from a single observation count once. Distinguish noise thresholds from confidence bounds, and continuum imaging from a pulsation search.
