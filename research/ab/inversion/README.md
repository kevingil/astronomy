# SPT-CL J0411−4819 · Do A and B show the same galaxy?

[Candidate and original spectra](../../../findings/spt0411-inner/) · [Earlier circular model](../model/) · [Euclid and other identifications](../catalog/) · [Test design](protocol.md)

**Partial lensing is plausible. The two brightest points cannot yet be identified as images of the same knot.** Both regions contain gas at z ≈ 0.9219. The independent spectral apertures give a velocity difference of about 8 km/s and a lookback time of 7.61 billion years in Planck18 cosmology. A single extended, irregular system and two nearby galaxies remain viable. Even separate galaxies could each be distorted by this cluster.

![MUSE sky and separate source reconstructions from regions A and B through a shared lens](extended.png)

The left panel is measured [O II] emission from 21–22 October 2025. The cross marks the central foreground galaxy. The middle and right panels show where the emitting gas would lie behind one possible lens. Each uses only the pixels on its side of the dashed strip. The two bright cores overlap within the estimated resolution. The broader extension in B falls partly in an area A cannot test. Gray marks poor coverage. Neither map measures the stellar shape, size or inclination. [Existing images](../catalog/) show a spiral near B and intense foreground light over A.

## Does the lens make independent predictions?

We fitted the lens using the earlier oxygen brightness and approximate outer arc constraints, then reconstructed A and B separately at each wavelength. We projected each reconstruction back through the lens to the other side with the seeing of 24–25 October. We used no free brightness rescaling for this test. The sky pixels are disjoint, but the fitted mass is shared. The outer-only case avoids using the inner light to constrain the mass. All four nights had already been viewed, so these are retrospective tests.

| Mass assumption | Does B's peak have an image on A's side? | Bright B flux geometrically repeated there | A predicts B | B predicts A | Correlation of the reconstructed maps |
|---|---|---:|---:|---:|---:|
| [Outer arc and priors only](outer.png) | Yes, displaced | 71% | 73/233 | 118/261 | 0.083 |
| [Flexible fit](extended.png) | No | 40% | 87/233 | 261/261 | 0.824 |
| [Heavier foreground galaxies](strongmass.png) | Yes, displaced | 61% | 109/233 | 260/261 | 0.901 |
| [Peak agreement imposed](tied.png) | Yes, by design | 68% | 122/233 | 258/261 | 0.796 |

The flexible fit predicts 87 of **96** bright B samples with adequate coverage. It cannot test the other 137. The median velocity differences where a bright prediction exists are 5 km/s from A to B and 15 km/s from B to A. A model can therefore repeat part of B without repeating its brightest point. The counts include many correlated samples. A geometric image anywhere on A's side need not coincide with peak A.

* [Ray tracing](multiple.csv) counts bright pixels with a lens-equation solution across the gap and weights by their observed flux. The finite root searches can miss solutions near a critical curve. [Geometry](geometry.csv) lists roots for B's center and the faint predictions just outside the fit. None gives a clean, independent third image.
* [Position checks](anchors.csv) use both the [line maxima](../model/peaks.csv) at pixels (132,97) and (154,120), 6.37″ apart, and the [original apertures](../../../findings/spt0411-inner/skydex/findings/code/muse-spt0411-inner/measure.py) at (132,96) and (153,121), 6.53″ apart. The answer to the geometric question in the table holds for both choices. Under the flexible lens the two line maxima ray trace 0.278″ apart. The separately reconstructed brightness maxima are 0.18″ apart, smaller than the approximate 0.36″ and 0.54″ horizontal point responses at the grid center. These widths are local resolution indicators. A blank denotes a failed response test.
* [Opposite-side predictions](opposite.csv) require integrated training signal above 40 on the target side and prediction above 25 in native summed cube units. At least 60% of the modeled weight must come from source cells with summed training response above 0.32. The table tests altered seeing, grid, smoothing, gap and swapped nights at fixed geometry. Swapping nights does not refit the mass.
* [Mock maps](controls.csv) show why appearance alone is weak evidence. Under the flexible fit the measured correlation is 0.824 across 60 shared bright cells. A fitted four-clump sky with no repeated image gives a median of 0.855, and a mock lens gives 0.903. Each uses 12 realizations of spatially smoothed noise. The simulations are conditional on fits to this field and cannot supply a false-positive rate.

## What does the gas motion tell us?

![Velocity along the bridge on both pairs of nights](velocity.png)

A [faint connection](bridge.csv) recurs between A and B. On the [curved path](path.csv) the velocity drops to about −115 km/s, returns to near zero at B and continues to +100 km/s beyond it. The connecting brightness threshold is 2.88 and 3.76 times the local robust scatter on the two halves. This is exploratory. The apertures overlap at the seeing scale and the path was chosen after viewing the data. A continuous arc, a disturbed galaxy or gas between interacting galaxies could give this pattern. The [hydrogen maps](hydrogen.csv) support Hβ at both positions. Hγ is stronger at A. Spatial scatter in a foreground-contaminated field cannot establish a line-ratio difference.

| Model | Later-night oxygen spectral RMS over the full field | Bright samples only |
|---|---:|---:|
| Two separate velocity fields across four light clumps | 1.633 | 2.695 |
| One source through a heavier-galaxy lens | 1.644 | 2.762 |
| One source through the flexible lens | 1.675 | 2.954 |
| Lens with peaks forced together | 1.697 | 2.903 |
| Four clumps sharing one smooth velocity field | 1.793 | 3.424 |
| One smooth light peak and velocity field | 2.415 | 4.840 |

Lower is better. The best two full-field scores differ by 0.7%. The comparison models describe light and motion on the sky without requiring repetition. Two independent flows could belong to one disturbed galaxy. The single smooth model performs poorly, but it only represents a narrow family of galaxies. These fits differ in flexibility and share correlated uncertainties. The scores give no probability of lensing.

**A positive clue.** In the flexible model the oxygen line shape predicted from A for the covered part of B has RMS 1.669 after fitting a separate amplitude at each location. The median is 1.654 for a simulated single lensed source and 2.139 for the simulated two-flow sky. In the reverse direction the corresponding values are 2.438, 2.560 and 3.189. [Transfer tests](transfer.csv) use 12 shifted half-difference noise maps per scenario, fixed masks and the fitted geometry. This particular motion pattern transfers well. Other galaxies with correlated motions, other lenses and other noise models remain possible.

**A countercheck.** Fitting each explanation on its own terms gives [similar spectral errors](kinematic.csv). With the amplitude free on every bright pixel, the heavier lens vs two-flow errors are 2.483 vs 2.461 on 24 October and 2.648 vs 2.559 on 25 October. The ranking can change with assumed seeing. [Individual nights](nights.csv) include ±18% seeing tests. Line shapes alone do not identify a repeated source.

## Model and limitations

* [Data](data.py) and [field extraction](field.py) use registered ESO MUSE blocks and check the flux array SHA-256 digests. We remove a local continuum, sum within 10 Å of 7163.6 Å and fit the [O II] doublet on a 5 km/s grid. We use the header seeing as a circular Gaussian approximation. The hydrogen check uses fixed wavelength windows. Hβ is near the detector edge.
* [Mass model](mass.py) uses a cored elliptical power-law potential, shifted halo, softened central galaxy, four possible neighbors and external shear. Axes are west and north in arcseconds from (62.7956728°, −48.32760431°). We adopt z = 0.424 for the lens and scale the deflection for the [published z = 1.771 arc](https://arxiv.org/pdf/2611.15891#page=4) by 0.71677 for z = 0.9219. Approximate VIS knots at (7.60, 2.48) and (4.08, −5.84) provide soft position and tangent constraints. Their exact correspondence is uncertain. The [VIS flags](../catalog/flags.csv), galaxy membership, mass weights and regularization scales limit the interpretation.
* [Brightness fitting](fit.py) compares eight lens cases and four empirical sky models inside 7.7″. [Parameters](models.csv) and [residuals](brightness.csv) include the fixed-mass cases. The flexible fits use both inner regions and a soft peak constraint. Their outer knot mismatches grow to about 0.25″ in the source plane. A narrow Gaussian scale reaches its lower bound of 0.045″ in the flexible and heavier fits. The light components are fitting functions. Their widths are unsuitable for measuring physical sizes.
* [Source inversion](invert.py) uses a shared 39 × 39 grid of 0.09″ cells, four rays per sky pixel, bilinear sampling, seeing convolution and regularized least squares. The grid origin is the midpoint of the two ray-traced peaks. We make no subsequent alignment. We exclude a 1.1″ strip centered at (west + north)/√2 = 1.5″. The penalty on adjacent differences is 0.75 with a small diagonal term. Negative solutions are retained in the analysis. The images display positive signal on one scale. The physical scale assumes 8.06 proper kpc per source-plane arcsecond and is subject to lens degeneracies.
* [Velocity models](kinematics.py) fit one or two projected rotation fields to the early velocity maps. Forward spectra use a common Gaussian width of 1.1 Å and red/blue ratio of 1.35, convolved with the nightly seeing. We evaluate unweighted errors in native cube units over the same wavelengths and footprint. This is a sensitivity study with local optimizations, no mass posterior or resolved stellar reconstruction.

## What would settle it?

Constrain the foreground mass independently using additional matched knots from other arcs, secure redshifts and stellar velocity dispersions. Predict positions, orientation reversals and velocities for multiple distinct features before examining sharper imaging or integral-field spectra. Matching those features in a second line would support repetition. Finding two independent stellar centers and gas velocity centers that fail those predictions would favor a pair. For now the redshift is supported and the counterimage interpretation remains on hold.

## Replay

Run from this directory with Python, NumPy, SciPy, Astropy 8, Matplotlib, Pillow and requests. The offline checks and the portable viewer need only standard Python and the files here.

```sh
python3 verify.py
python3 report.py /tmp/SPT-J0411-inversion.html
export INNER="$PWD/../../../xrayhunt_runs/ab/inner"
python3 ../../../findings/spt0411-inner/skydex/findings/code/muse-spt0411-inner/archive.py "$INNER"
sh run.sh
```

The [archive manifest](../../../findings/spt0411-inner/skydex/findings/code/muse-spt0411-inner/inputs.csv) contains the ESO identifiers and cutouts. Set PYTHON to a specific interpreter if needed. Intermediate arrays default to xrayhunt_runs/ab/j41-cache under the repository root. Set J41_CACHE to change that location. The optional VIS inspection in data.py requires the [Euclid cutout](../catalog/vis.py). It is unnecessary for replay with the recorded knot positions.
