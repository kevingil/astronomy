# Repeat JWST IFU observations

Use MAST public science NIRSpec IFU cubes. Pair observations above 900 s
with catalog positions within 1.1″, grating families in common and start
at least 12 h after the earlier end. The target list is an extragalactic
subset chosen before examining spectra. Use the deepest minimum-exposure
pair per selected name. Include a background pointing as a control. Confirm
times and visit IDs from science headers. Freeze before accessing late spectra.

Search [O III] 5008 in vacuum off center (0.45″ to 1.95″) using a 3D
Gaussian filter and sideband subtraction. Require spatial and local spectral
contrast of 4.5 or more, 4960 support of 2.5 or more and Hβ or Hα of 2.5
or more. Apply identical masks and filters to both signs. Keep all strong
extrema. Group adjacent maxima at the same redshift for interpretation.
The central targets are not new discoveries. Measure the strengths of the
same lines at the primary as a check on host contamination.

At the frozen sky coordinates in the later product, use the nearest pixel,
the nearest channel to the original 5008 prediction and the same ±1-channel
tolerance for companions. Require scores of 4, 2 and 2 respectively and
retain the original Balmer choice. No recentering on a brighter late peak.
Log insufficient coverage. Any absolute or relative astrometric corrections
after this test are exploratory. Flag emission coincident in velocity
with bright target lines, instrumental structure and existing known images.
A repeat is a follow-up trigger only. Require native spectra, independently
resolved continuum, a distinct host, reliable velocities and priority
checks before claiming a new object. All field, wavelength and filter
trials must enter a final false-alarm calculation.
