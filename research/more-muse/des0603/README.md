# A compact emitter beside the Carousel Lens arc

**Optical trial 2 has a secure gas redshift and a possible optical counterpart.** The source is at approximately **90.98990°, −35.97093°** in the Legacy Surveys frame. [O III] 5007, 4959 and Hβ repeat in two sets of MUSE observations at **z ≈ 0.4956**. Both optical Hubble exposures and Euclid VIS show a faint knot. An independent stellar system, its intrinsic shape and discovery priority remain unconfirmed.

![Hubble knot, the nearby cluster galaxy and two redshift planes with spectra](evidence.png)

The turquoise marker identifies the foreground line source. The yellow marker identifies published cluster member 2667. The narrow diagonal arc is much farther away. Top panels use separate stretches. Bottom panels are adjacent-continuum-subtracted spectra in a 0.8″ radius aperture. The zero point on each wavelength axis is predicted by a common redshift. Hβ is weaker and noisier.

## Distance and line identification

[Free line fits](fits.csv) in four blocks give the following means. The oxygen lines have an integrated flux ratio of about 3.1, consistent with the expected ratio of about 3. One weak-line width hits a lower bound. [O II] near the 5577 Å night-sky line is unreliable and is excluded from the redshift. Additional Balmer lines were inconclusive.

| Transition | Mean redshift | Mean fitted flux, 10⁻¹⁷ erg s⁻¹ cm⁻² |
|---|---:|---:|
| [O III] 5007 | 0.495621 | 1.03 |
| [O III] 4959 | 0.495628 | 0.33 |
| Hβ | 0.495582 | 0.29 |

The scatter among four 5007 fits is 0.000016. This omits systematic errors, including wavelength calibration and peculiar motion. The [Planck18 conversion](distance.csv) gives **2.89 Gpc luminosity distance**, 1.29 Gpc angular diameter distance, 5.16 billion years of lookback time and about 6.26 kpc per arcsecond. These are model estimates for the gas. A redshift near that of the cluster cannot establish membership or a physical connection to 2667 by itself.

## Independent observations and controls

The [protocol](protocol.md) and [hashed predictions](freeze.sha256) used the 2024 December 8 data for detection and 2025 January 1 for validation. Each night has eight distinct raw exposures. In the optical search, trial 2 scored 21.96, 7.60 and 4.71 on its three best channels and 26.96, 6.87 and 5.79 at those same positions and wavelengths in the later data. These numbers are normalized contrasts, not calibrated significances.

| Test | Positive repeats / predictions | Negative repeats / predictions |
|---|---:|---:|
| [Optical](tests.csv) | 6 / 7 | 4 / 15 |
| [Blue](blue-results.csv) | 9 / 13 | 13 / 14 |
| [Ultraviolet](uv-results.csv) | 1 / 4 | 0 / 3 |
| [Carbon](carbon-results.csv) | 4 / 11 | 10 / 23 |

These tests overlap and repeat continuum residuals, spatially extended lines and negative side lobes of bright sources. There are 20 positive and 27 negative repeats across 90 signed predictions. The counts rule out treating a generic repeat as a discovery. The [full tables](cross.csv), [line fits](fitted.csv) and [footprint](footprint.png) include all positive repeats. The UV repeat is near published image 12c. The multiple z ≈ 0.962 detections trace a known lensed system.

A [second frozen test](replication.md) used two previously unexamined products from separate programs, with eight more independent exposures. **It failed the full three-line condition.** Fixed line sums divided by the scatter in 36 neighboring channels are below. These comparisons include [the neighboring galaxy and 12 other positions](replication.csv). Control apertures and neighboring wavelengths need not be statistically independent.

| Date | 5007 | 4959 | Hβ | 5007 position error |
|---|---:|---:|---:|---:|
| 2022 September 9 | 2.60 | 2.62 | −0.06 | 0.13″ |
| 2023 September 30 | 11.58 | 3.77 | −0.22 | 0.08″ |

Both oxygen peaks in 2023 support the identification. The older data do not independently confirm Hβ. The full span is about 28 months. The archive's MUSE-DEEP reduction reuses exposures and contributes no additional confirmation.

## What the images establish

[Wider maps](member.png) show the gas peak 2.84″ from the center of 2667. The [PSF comparison](psf.csv) against star 2357 is consistent with spatially unresolved gas. In the four main blocks its Gaussian widths are 0.73″, 0.74″, 0.49″ and 0.57″ versus 0.75″, 0.73″, 0.57″ and 0.58″ for the star. A local continuum [registration](ties.csv) excluding the source shifts the oxygen peak toward the optical knot. Its residual offset is about 0.09″, varying with the references.

![Independent HST cutouts, north up and west right](exposures.png)

Two 300 s F200LP exposures show a faint peak 0.15″–0.22″ north of the nominal gas coordinates. The three F140W images give weak and inconsistent evidence. The combined optical [Gaussian fit](shape.csv) at radius 0.225″ gives observed widths of 0.30″ × 0.15″ against a 0.10″ star. The individual shapes are sensitive to fitting radius, sky and nearby arc light. When each exposure has to predict the other's shape, only one prefers the extended profile. See [injection controls](injections.csv) and [residuals](shape.png). The control comparisons are exploratory and depend on smoothing, masks and selection.

[Local aperture photometry](controls.csv) gives approximately 0.45 and 0.60 electrons/s in a 0.135″ aperture above the local background. Of 516 other grid positions, 11 are at least as bright in the combined optical image. The [filter calculation](budget.csv) uses the two [SVO throughput curves](throughput.csv) and header PHOTFLAM. Summed estimates from six candidate lines over a much wider MUSE aperture amount to roughly 0.07–0.10 electrons/s. The estimate is sensitive to sky residuals and omits unmeasured lines. The measured lines alone are unlikely to explain all the light. Light from the arc or a projection can contribute, and the optical elongation remains unconfirmed.

## Independent optical test with Euclid

The [Euclid DR1 Wide catalog](euclid-objects.csv) has eight entries within 5.4″. The closest lies 1.43″ away. The catalog ID links to a [spectrum](euclid-spectra.csv) belonging to that catalog entry. Its [redshift solutions](euclid-z.csv) cannot establish a redshift for this knot.

![VIS compared with fixed point and extended templates](prediction.png)

The [prediction](prediction.md) used the position and observed shape in Hubble F200LP, measured before opening the [Euclid cutouts](euclid-tiles.csv). A stellar control gives 0.208″ FWHM. A plane and smoothed, masked Hubble template account for the neighboring arc. We fit a point or extended source at one fixed position. Left to right, the panels show the masked template, Euclid VIS, and residuals in the 0.65″ fitting circle for each model.

**Euclid supports the light peak. It does not independently confirm its extent.** The first [calculation](prediction.csv) found amplitude 6.94 times the robust scatter of other patches. Six of 276 injected point sources had an extension gain at least as large. That test masked the knot from the Hubble template but left the central light in other patches. With the same 0.285″ mask at every position, [19 of 276](sensitivity.csv) point injections have equal or larger gains. Fifteen unmodified positions have at least as much light. These real patches include other galaxies. The scatter ratio is not a Gaussian significance. The amplitude stays positive across changes to the mask and ±0.05″ northward shifts. The extension test misses its preset 99th percentile threshold throughout. The exploratory Y, J and H results are each below one control scatter.

## Earlier work and decision

[Sheu et al.](https://arxiv.org/abs/2408.10320) identify the thin arc as source 5 near z = 1.432. [The Carousel Lens I, Tables 2–3](https://arxiv.org/abs/2601.14422) reports member 2667 at z ≈ 0.495. The paper extracted spectra at DR10 positions within a 1″ radius. Member 2667 is offset from the new line peak by considerably more than that radius. Gas associated with that galaxy, including stripped material or a star-forming complex, remains possible. A projected separation of about 18 kpc at this redshift does not imply isolation.

[Catalog checks](checks.csv) returned two NED images 5a and 5b near z = 1.432 and no SIMBAD objects within 5.4″ from the Harvard mirror. The US VizieR response includes a DR8 position 0.994″ away and a constellation record, which is not a source. The Strasbourg requests failed. The interactive Legacy viewer returned HTML, so we checked actual [DR10](dr10-objects.csv) and [DR11](legacy-objects.csv) Tractor tables. The nearest centers are 1.21″ and 1.20″ away. HST entries 499 and 539 are about 0.7″ away along the arc. A centroid gap is not evidence that an earlier segmentation excluded every part of the knot.

The [survey and modeling papers](lens-papers.csv) and [later work](lens-more.csv) were reviewed for this field. GitHub searches of macrogrants/skydex on 2026-12-17 for Carousel, 0603-3558 and 90.9899 returned no relevant finding or PR. The coordinate string also occurs in an unrelated time series. The record does not establish comprehensive priority over all catalogs, submissions or unpublished work.

**Retain as a compact line source.** The decisive test for a separate galaxy is resolved stellar light at the same redshift, isolated from the background arc and 2667. A spatially resolved velocity field and deeper continuum imaging could test the gas-cloud alternative. [Reproduction notes](reproduce.md) list the inputs and analysis sequence.
