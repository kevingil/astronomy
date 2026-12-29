# A compact emitter west of J0224−4711

> **Follow-up on 18 December 2026.** The [western peak matches LE3](../surveys/assessment/west/). Keep this earlier assessment as research.

[Fixed predictions](trials.csv) · [Repeat results](results.csv) · [Visit IDs](visits.csv) · [Native fits](native.csv) · [Distance calculation](distance.csv) · [Reproduction](replay.md)

**Strong evidence for a separate peak of line emission at z ≈ 6.5211. The stellar host, intrinsic shape and discovery priority remain unconfirmed.** Two JWST programs resolve the peak from the quasar nucleus. A compact satellite, a star-forming region belonging to a larger system and gas illuminated by the quasar remain plausible. No public submission has been made.

## Where to look

The [oxygen maps](gas.csv) put the peak 1.702″ west and 0.060″ north of the nucleus in the first visit, 1.710″ west and 0.062″ north in the second. On the NIRCam frame this is approximately **36.10992°, −47.19147° ICRS** (02h 24m 26.38s, −47° 11′ 29.3″). Treat 0.1″ as a practical matching scale. It is one IFU pixel, not a calibrated error ellipse. The projected separation is about 9.5 kpc at the gas redshift.

The frozen trial at 36.110006958°, −47.191479877° was 1.494″ from the commanded position. Both visits passed at that original sky position before any adjustment. The refined position above uses the measured nucleus in each image as a common origin. This distinction matters because the absolute astrometry differs between visits.

![Two repeated sites in the native spectra](quasars.png)

The first two rows are J0224. The last two recover a previously reported companion near J0020. The cyan circle is the original aperture. The white cross marks a bright continuum pixel. At right, teal curves are native data in units of local scatter and orange curves are independent Gaussian fits. Each spectrum uses pixels within 0.21″, with a local annulus and a quasar exclusion. The maps use 0.1″ pixels, west right and north up.

## What repeats

| Measurement | JWST 4691, 30 September 2024 | JWST 4528, 11 October 2024 |
|---|---:|---:|
| Visit ID | 04691001001 | 04528003001 |
| [O III] 5008 fitted redshift | 6.52121 | 6.52097 |
| [O III] 5008 peak / sideband scatter | 20.4 | 12.1 |
| [O III] 4960 | 7.1 | 3.3 |
| Hβ | 6.3 | 2.6 |
| Hα | 4.7 | 4.1 |
| Free [O III] flux ratio | 3.05 | 4.20 |

The weaker lines have substantial scatter. Hβ in the later visit is marginal. The stronger oxygen line is narrow, with observed Gaussian widths of 66 and 74 km/s before removal of instrumental broadening. The 5008/4960 ratios come from independently fitted flux proxies in frequency units. The first is close to the expected value of about 3. The later one is less precise. These are descriptive fits, with no error propagation from the pipeline variance cube.

The mean of the two 5008 fits gives z = 6.52109. The one-channel scale is Δz ≈ 0.00133, larger than their half-difference of 0.00012. Under Astropy Planck18 this gives a **luminosity distance of 64.95 Gpc**, a comoving radial distance of 8.64 Gpc and a lookback time of 12.95 billion years. Shifting the line by one channel changes the luminosity distance by about 0.015 Gpc. This is a sensitivity test. Cosmology, absolute wavelength calibration and peculiar velocities contribute additional uncertainty. The redshift applies to the gas. The quasar's published [C II] redshift is 6.5222 ([Wang et al., 2024](https://arxiv.org/abs/2404.15413)), only about 44 km/s away in projection along the line of sight.

## Is it resolved?

![Webb images around the western feature](j0224.png)

The orange circle falls on a diffraction spike. All three filters show nearby light. The 2022 imaging predates both IFU observations. In the individual [pipeline catalogs](catalog.csv), the closest entries to the original trial are 1.50″, 0.87″ and 1.50″ away respectively. The bright quasar can conceal or fragment nearby catalog entries.

![After 180-degree quasar subtraction](mirror.png)

Subtracting the opposite side of the quasar leaves the strongest feature in F356W. This filter includes [O III] and Hβ at this redshift. The stellar continuum is less secure. In [35 comparison apertures](controls.csv) at the same radius, two in F115W and one in F200W were at least as bright after subtraction. Rotated pairs are dependent. The [size fit](shape.csv) in F200W is unstable under subtraction. The apparent short axis in F115W is smaller than the reference PSF.

![Empirical templates and residuals](empirical.png)

A second exploratory subtraction uses [13 compact reference cutouts](stars.csv) from the same program, five each for F115W and F200W and three for F356W. Catalog selection does not verify stellar identity. The [median templates](empirical.csv) leave short-wavelength peaks within 0.03″ of the gas. The two responses exceed the [47 comparison positions](angles.csv) in each band, with local contrasts of 3.55 and 3.26. The angular controls overlap in background area. This supports associated light. Individual references sometimes erase the peak or drive the fit against its bounds, particularly the shared reference about 57″ away. The median F356W model leaves obvious structure. These data do not provide a stable stellar size.

![Oxygen sizes compared with the quasar continuum](gas.png)

The [gas fits](gas.csv) give apparent full widths of 0.228″ × 0.179″ and 0.282″ × 0.189″, against continuum widths near 0.202″ × 0.176″. A point-source template injected into [offset spectral windows](injections.csv) reached at least the observed area in 65/213 and 12/216 cases. The template uses the quasar core, so intrinsic quasar structure, wavelength-dependent optics, the detector edge and resampling limit the test. The data separate the emitter from the quasar but do not reliably determine the emitter's own dimensions.

## Additional checks on the western peak

A [targeted ASPIRE grism test](slitless/) finds both oxygen lines in the six-dither median at their predicted wavelengths. The stronger line fell below the required score in the last three dithers. This is partial support from an additional instrument.

![Red and blue photocenters against injected point sources](velocity.png)

The orange vectors connect the origin to the [measured offsets](velocity.csv) between the red and blue sides of [O III] 5008. Blue points show [injected point sources](velocity-controls.csv) in offset channels of the same spatial pixels. The 50.7 and 40.0 milliarcsecond offsets were reached by 1/213 and 5/214 controls respectively. The second visit fails the [99th-percentile criterion](velocity.md). These are diagnostic fractions from overlapping spectral windows.

The [position angles](crosslines.csv) change from 262.9° to 277.1° east of north, a 14.2° change. The aperture angle changes by 16.4°. The close correspondence leaves an instrumental origin plausible. The weaker oxygen line and Hβ do not reliably recover the direction. Their centroids are noisy, particularly when a continuum-subtracted sum approaches zero. The offset cannot establish rotation or intrinsic form.

## Independent carbon test

The [prediction](carbon.md) placed [C II] at 252.69367 GHz. The [three projects](carbon.csv) have clear central emission. Their scores at the western position are 0.89, 1.37 and 0.07 in units of spatial scatter. No project met the threshold of 4. Two spectral windows from a single project count together. The highest-resolution cutout was reduced in size after the first download exceeded the size limit. The line window and target coordinates remained fixed. A lack of [C II] at this sensitivity cannot exclude ionized gas or a faint galaxy.

![ALMA maps at the predicted frequency](carbon.png)

## Prior work

- [Perna et al., figure 7](https://arxiv.org/pdf/2609.37625#page=10) analyzes the central emission of J0224 using program 4528. The displayed central region does not extend to the western peak. The paper points to a forthcoming environmental analysis by Prieto-Jiménez et al. A [MAST data record created 5 November 2026](https://doi.org/10.17909/9z3n-8k88) explicitly covers this quasar. The record does not identify individual sources. That team's analysis could already include this one.
- [ASPIRE](https://arxiv.org/abs/2602.04979) surveyed this field. Its [clustering table](https://arxiv.org/abs/2602.04974) begins at 0.06 comoving Mpc/h in projected radius. This position is at roughly 0.048 in those units. An empty first bin cannot establish novelty. A complete object-level catalog cross-check remains outstanding.
- NED and SIMBAD returned the quasar at this location. The [search logs](priority.csv) include unsuccessful VizieR requests. The [literature](papers.csv), [aliases](aliases.csv), [author](citations.csv) and [DOI](doi.csv) checks are partial. A search of SkyDex code at revision 050fbe2 and pull requests for J0224, J0020, jw04691 and 36.1099 found no clear corresponding report. This cannot establish priority.
- The **southwest peak at J0020−3653** is consistent with [Marshall et al. 2023, Region 4](https://arxiv.org/abs/2302.04795), including direction, projected separation and velocity. Its recovery is a positive control.

## Search accounting

Of [15,981 public records](observations.csv), 5,743 were cubes. There were 275 [possible pairs](pairs.csv), including repeated combinations of the same observations. The [selected sample](selected.csv) contains 20 pointing pairs including a background field. The [signed search](protocol.md) retained 14,381 local extrema and froze 65 positive and 27 negative three-line trials. Two positive and one negative prediction lacked complete later coverage. Of 89 covered tests, 21 positive and two negative tests repeated. Fifteen positive repeats fall in MS1358, Z6.1–6.2 and SGAS1110 arc pointings. Other repeats include JADES 159717, J0217 and DC-417567. Peaks on the same target do not count as separate galaxies.

[Shifting the line pattern](shifted.csv) at the later fixed positions gave 42 passes among 123,070 positive channel tests and six among 53,915 negative ones. At J0224 no other tested channel passed among 3,053 outside the ±15-channel exclusion. Adjacent channels are correlated, true emission contaminates controls and sky positions overlap. These diagnostics do not provide a calibrated survey-wide false-alarm probability. Any claim of a new galaxy would require accounting for all searches and stronger evidence of a distinct host.

The most discriminating further evidence would be a direct image in a line-free band at a different roll angle, a secure resolved stellar profile after empirical PSF subtraction and an object-level comparison against the ASPIRE and GA-NIFS work.
