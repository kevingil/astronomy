# SPT J0411 northeast field

[Trial 226](kinematics/) · Four lines establish a gas redshift near 0.4097. A foreground spiral arm overlaps the position. [One-page comparison](kinematics/trial226.pdf)

[Single-feature search](isolated/) · Trial 379 recovers earlier trial 225. [Updated catalog check](perimeter/priority/field/epochs/) · Peaks 242, 84 and 89 all have earlier Euclid detections.

[Western foreground pair and extended search](perimeter/) · [Two-page evidence report](perimeter/foreground.pdf)

[Research register](../REGISTER.md) · [Protocol](protocol.md) · [Discovery list](discoveries.csv) · [Validation results](validation.csv) · [Native fits](line-fits.csv)

**No confirmed new galaxy in this pass.** Two objects merited detailed follow-up. One has a plausible existing catalog entry. The other has repeated gas emission without a secure resolved host.

![MUSE line profiles at the two positions on the early nights and last night](profiles.png)

Each panel shows summed aperture flux density in units of 10⁻²⁰ erg s⁻¹ cm⁻² Å⁻¹ after local background subtraction. The vertical line marks the predicted wavelength at the indicated approximate redshift. The extractions are follow-up measurements with a 0.62″ radius. Only the original grid tests were frozen before replication.

## 84 · Compact resolved light with a plausible earlier identification

The VIS peak at **62.804145°, −48.317131°** (ICRS) is about 0.28″ from the grid position. Its offset from that position matches the [O III] 5007 maps, whose fitted centers lie 0.21–0.24″ west and 0.13–0.17″ south. The wider-field calibration differs from the original registration by 0.016–0.036″ across the four blocks. Median residuals of individual registration matches are about 0.08″.

* [O III] 5007 gives a mean **z = 0.412597** with block scatter 0.000039. Hα gives 0.412574 with scatter 0.000021. Hβ and [O III] 4959 agree. The freely fitted oxygen flux ratios range from 2.27 to 3.53 around the expected 2.98. The blue [O II] blend is poorly fit by a single Gaussian. The bright neighbor near trial 17 gives z ≈ 0.32047, excluding a common gas system. The quoted scatters omit calibration and peculiar velocity uncertainties.
* Under Planck18, z = 0.41259 implies luminosity distance **2.324 Gpc**, comoving distance 1.645 Gpc, angular diameter distance 1.164 Gpc and lookback time 4.52 Gyr. These are conditional on cosmology and the host association. At this redshift a 300 km/s peculiar velocity alone would correspond to about 0.0014 in redshift.
* A [Gaussian plus local quadratic background](widths.csv) gives apparent full widths at half maximum **0.369″ × 0.280″** on Euclid DR1 deep VIS against about 0.200″ for compact references. With Gaussian quadrature subtraction this is about 1.75 × 1.11 kpc at 5.65 kpc/arcsec, before any lens correction. These are widths, not outer diameters. [Empirical templates](psf.csv) from three compact field sources all fit better when broadened. VIS major widths remain 0.354–0.378″ across six local fits. Q1 shares survey inputs and is not independent confirmation. Near-infrared fits are sensitive to the bright neighbor. VIS flags in the central 7×7 include 16777216 and 16777232. A definitive shape analysis would require exposure-level masks and PSFs.
* Folding the measured lines through the [SVO VIS bandpass](https://svo2.cab.inta-csic.es/theory/fps/fps.php?ID=Euclid/VIS.vis) gives about 12 nJy versus 95–116 nJy in the optical fits. This supports continuum emission but mixes aperture and model photometry. [Line-masked MUSE amplitudes](continuum.csv) are positive but sensitive to background. A stellar population or disk classification would require stronger evidence.
* [Legacy Surveys DR11](https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/south/tractor/062/tractor-0626m482.fits) primary object **0626m482-10305** lies **0.364″** from the VIS center and only about 0.10″ from the MUSE grid position. Its point-source model, maskbits 65536, r-band signal-to-noise 6.73 and fracflux_r 2.50 require caution. The DR10 nearest component was 1.68″ away. A blended prior detection remains plausible. This prevents a new-object claim even if the redshift and resolved width add useful information.

![Trial 84 in Euclid and MUSE](field-84.png)

## 116 · Gas near a brighter emission complex

The trial at **62.814926°, −48.308968°** repeats in [O II] and [O III] 5007 at **z ≈ 0.4252**. The weak oxygen line has validation score 2.21. Hβ is noisy. [Native fits](structure.csv) at the stronger peak 2.5″ west and 2.48″ south yield z ≈ 0.42449. The line-of-sight difference is roughly 150 km/s. The local annulus crosses emission between the peaks and can introduce negative flux. The maps alone cannot determine whether the gas is connected.

The nearest [VIS fluctuation](vis-116.csv) is narrower than the comparison PSF. A brighter peak about 1″ away has near-PSF width and lacks comparable [O III] at its own position. Do not assign either peak the gas distance. Seek higher-resolution spectroscopy spanning both emission regions and deeper independent continuum images.

![Trial 116 in Euclid and MUSE](field-116.png)

Maps are 8.2″ across with west to the right and north up. Green circles mark the 0.6″ neighborhood of the grid position. Cyan marks show the original [catalog subset](../surveys/ab/catalog/catalog.csv), which excludes DR11. The upper panels use Euclid images. The lower panels show smoothed, sideband-subtracted line maps in independently scaled stretches. The label “weak” denotes [O III] 4959.

## Search accounting and limitations

The eight raw exposures are split between two [discovery blocks](discover.csv) and two [last-night blocks](validate.csv). The earlier study covered a 17″ radius. We retained both signs across the enlarged field. Repeated trials are correlated and can count several positions in a single galaxy. In 221 frozen hypotheses, 60 of 76 positives and 91 of 145 negatives passed the screen. **The Gaussian reference tails are unreliable as discovery probabilities.** Bright-line sidebands produce repeatable negative features and galaxy continua contain real absorption. Values of zero in the tail column reflect floating-point underflow. Interpret the screen only as a way to prioritize raw spectra.

Beyond 22″, six of eight positive and three of seven negative trials repeated. Negative 58 and 80 flank the bright lines of 17. Negative 208 falls on a cataloged galaxy. The other positive repeats 17, 97, 146 and 170 have nearby catalog centers. Trials 89 and 190 lack complete last-night coverage. See [DR10 and DR11 distances](legacy.csv). All selected grid points outside 22″ still require checking for overlap with earlier cutouts before asserting independent discovery.

[Injection tests](injections.csv) recovered 1/13, 7/9 and 14/14 at peak levels 4, 10 and 25 in native flux units. This small test uses three real spectral sections and synthetic Gaussian sources around z ≈ 0.30. It omits the full-range local-noise correction. It does not measure survey completeness.

The [first](prior.csv), [extended](extended.csv) and [follow-up](follow.csv) query logs record transport status. HTTP 200 can contain error XML or HTML. Successful checks include Euclid DR1 deep and wide, Q1, Gaia, NED, SIMBAD, the two Legacy brick files, selected INSPIRE queries, ESO program bibliography and SkyDex PR keywords. No complete priority audit was established. NOIRLab returned database errors, several VizieR queries failed, ADS needed authentication, MAST lookups failed, and CADC reported database exhaustion. The earlier [catalog snapshot](../surveys/ab/catalog/requests.csv) provides partial coverage. The failed viewer catalog calls were replaced by direct Tractor files. The SkyDex tree alone cannot exclude duplicates.

## Reproduce

Use a scratch checkout, Python 3.12, NumPy 2, SciPy, Astropy, Matplotlib and requests. Large inputs stay under the ignored xrayhunt_runs folder. Run from this directory. Preserve the original [hash manifest](freeze.sha256). It includes the historical discovery download log, so compare science hashes if archive serialization changes. Run the freeze command only on a fresh analysis without a manifest.

```sh
sha256sum -c freeze.sha256
python imaging.py
python retrieve.py discover
python grid.py discover
python inject.py
python search.py
sha256sum -c freeze.sha256
python retrieve.py validate
python grid.py validate
python validate.py test
python coverage.py discover
python coverage.py validate
python spectra.py 84 116 17 97 146 170
python fit.py
python prior.py
python extend.py
python follow.py
python morph.py
python continuum.py
python neighbors.py
python investigate.py
python profiles.py
```

[Deep imaging](imaging.csv) and [additional bands](extra-images.csv) use IRSA Euclid tile byte ranges. The initial [registration](../surveys/ab/muse/ne-offsets.csv) was checked separately for [early](discover-offsets.csv) and [late](validate-offsets.csv) observations. The two validation blocks share a date.

## Exploratory cross-checks after validation

Two further tests reused these data. They cannot provide fresh confirmation of the initial search.

* [Optical peaks](optical.csv) from the smoothed VIS residual above 0.002 ADU/s and over 0.75″ from both the original catalog subset and DR11 supplied 98 positions. [Nine-line search](optical.py) tests produced [513 hypotheses](optical-trials.csv), including adjacent redshift ties. The [later-night comparison](optical-test.csv) returned 185 positive and 199 negative repeats. All positive repeats were within 22″ of the pointing center. Many trace the same bright complexes.
* The [Hα and oxygen screen](paired.py) required both lines in discovery with weaker-line support. Of [46 trials](pairs-trials.csv), [42 repeated](pairs.csv). Only one positive outside 17″ lay over 0.8″ from both comparison sets. Its position and z ≈ 0.411 coincide with trial 62, about 1.36″ from the much brighter trial 3 at the same redshift. It provides no secure separate host.

Run `python optical.py` and `python paired.py` with the original grids and the direct DR11 brick in cache. These additional tests increase the number of comparisons. Do not pool their reference scores as independent detections.

## Independent follow-up coverage

The [archive requests](footprints.csv) and [fallback checks](fallback.csv) found no ESO spectra or cubes extending past 0.95 μm and no ALMA cubes at NE 116, ACT 192 or ACT 200 in the specified footprint queries. MAST returned TESS and GALEX imaging plus TESS products for NE 116 and ACT 192. The ACT 200 MAST cone timed out. The three Hubble Source Catalog checks were empty. CADC failed. [ESA JWST pointing searches](esasky-poly.csv) returned no observation centers within 0.12° at those three positions or NE 84. Both [footprint](esasky.csv) and polygon geometry queries failed, so the pointing search does not establish absence of coverage.

The [next-field inventory](multinight.csv) cross-checks 28 other MUSE target names with at least two distinct integer MJD values against JWST centers within 0.1°. Counts refer to archive records, not independent visits or guaranteed slit coverage. [Requests](multinight-requests.csv) retain the selection. Use `python shortlist.py` before the [GS347 check](../gs347/). Run `python verify.py` for offline verification of both SPT search manifests and their trial tables.

## Ultraviolet follow-up

The [two-pointing search](uv/) found one positive repeat. The northeast neon doublet supports the existing z ≈ 0.431 complex.

The [carbon search](carbon/) identifies an emission-line candidate near z ≈ 2.6627 at trial 95. Trial numbers are local to each search.

[Trial 84 crowding audit](blend84/) compares the DR11 stacks and models with two-source fits on Euclid VIS. There is no secure second source at the DR11 position. A blended prior detection remains plausible.

[Stellar absorption pilot](stellar/) tests calcium and supporting features at 98 optical residuals. The single positive repeat fails the spatial attribution check.

[Joint extraction in both SPT pointings](../deblend/) resolves the gas south of WISEA J041115.33−481837.8. [Two-page evidence report](../deblend/plume.pdf).
