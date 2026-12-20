# eRASS1 J050129.5−073309

**Stellar redshift near 0.770 for the brighter central galaxy.** This is a measurement of a previously recognized lens candidate. Neither a new galaxy nor a second deflector is established. The quasar is much farther away, at z ≈ 2.47.

![Hubble and MUSE registration on the two quasar images](registration.png)

The gold galaxy marker is the rounded position in [the discovery paper](https://arxiv.org/abs/2304.02499), not the measured Hubble center. Its spectroscopy did not establish a lens redshift. The [Gaia time-delay paper](https://arxiv.org/abs/2612.02659) leaves the lens redshift blank. [Aliases](aliases.csv), [paper candidates](papers.csv), [full text checks](later.csv) and the [field inventory](../preflight/) are incomplete priority checks. ESO program 114.27CU.001 explicitly set out to study the lens and host.

## The two central peaks

The [individual images](core.png) show two extended concentrations about 0.54″ apart. Both have pipeline entries. For example, ACS 17444 visits 01 and 02 give IDs 432 and 436, and 414 and 418 respectively. Local Gaussian [widths](widths.csv) across five images range from 0.185″ to 0.212″ for the brighter southern core and 0.164″ to 0.223″ for the northern one. Star widths are 0.105″–0.115″. The filtered images also highlight diffraction features. The light profiles alone do not identify a lensing mass.

The southern center is approximately (75.372854°, −7.551586°). [Joint extraction](aperture.py) used Gaussian weights of either 0.085″ or 0.15″ dispersion for both peaks plus a quadratic background at every wavelength. A scan of [SDSS template 023](template.csv) over 0.02–1.30 gives [early and late contrasts](stellar.csv) of 9.41 and 11.63 at z = 0.7700 for the narrower fit. This is an exploratory correlation score with correlated errors. [Separate Ca K and H fits](calcium.csv) give z = 0.76981 and 0.76986. One width hits its upper limit. The broad-aperture estimates are 0.77007 and 0.76938. Use z ≈ 0.770 given blending and profile uncertainty. The combined fit implies a [Planck18 luminosity distance](distance.csv) of 4.92 Gpc, angular diameter distance of 1.57 Gpc and lookback time of 6.87 Gyr. The northern spectrum is much weaker and unstable with extraction width.

![Split calcium fits and comparison spectra of the known quasar images](spectra.png)

Left panels show smoothed template amplitudes in native flux-density units for the two cores and normalized quasar light below. The upper-right dashed lines predict Mg II at the stellar redshift. A **different** [pair of troughs](magnesium.csv) near 4968 and 4980 Å recurs in both quasar images. An Mg II interpretation gives z ≈ 0.777, with stronger absorption in B. The identification, transverse extent and physical association are open. Do not use these troughs as confirmation of the stellar redshift.

## Search for other sources

The [protocol](protocol.md) split [17 raw exposures](muse.csv) from five dates into three blocks for prediction and three for testing. All [26 signed trials](freeze.sha256) were fixed before testing. No optical or blue predictions and no [UV repeats](uv-results.csv) in three trials. [Carbon](carbon-results.csv) repeated in 13 of 19 positive and three of four negative trials. Every positive repeat lies within 0.85″ of A. Several incompatible redshifts use the same broad quasar features. Others use channels near the sodium mask edge. These are poor evidence for another emitter.

## Reproduction

From this directory run `python camera.py`, `python literature.py`, `python locate.py`, `python frame.py`, then `python run.py`. The [early](discover.csv) and [late](validate.csv) manifests record the streamed input arrays. Use `core.py`, `widths.py`, `aperture.py`, `template.py`, `stellar.py`, `quasar.py`, `illustrate.py` and `confirm.py` in order for the exploratory follow-up. The templates, masks and fitted apertures are data-dependent. Run `python check.py` offline to verify the saved evidence.
