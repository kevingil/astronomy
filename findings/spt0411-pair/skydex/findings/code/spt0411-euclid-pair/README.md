# Reproducing the SPT J0411 position test

Use Python 3.12. From this folder run the following commands, using the same environment throughout.

```sh
python -m pip install -r requirements.txt
python verify.py
python controls.py
python figure.py
python archive.py /tmp/spt0411-cache
```

The first two scripts use compact derived tables. The third regenerates the images. The optional last step needs about 3.2 GiB of space for 16 public ESO cutouts. It verifies the DATA hashes, exposure lists, wavelength axes and registration offsets, then recomputes both measurement tables. Use `--block 0` for a single block. Run with assertions enabled. Input changes stop the replay. A current archive outage cannot be interpreted as evidence about the source.

## Inputs and definitions

* The two positions come from ALPHA_J2000 and DELTA_J2000 in [Euclid Q1](https://eas.esac.esa.int/sas-dd/data?TAPCLIENT=ASTROQUERY&RELEASE=q1&FILE_NAME=EUC_VIS_SWL-CAT-003607-00-1-0000000__20241016T234235.448549Z.fits&RETRIEVAL_TYPE=FILE), extension 138 with primary at index 0. Use the NUMBER column on detector 3-6.E only. Both FLAGS values are 3. `target` is the search label and `dist` the offset in arcseconds from the earlier fitted light peak at 62.803176°, −48.316786°. The earlier fitted pair separation of 0.804″ differs from the catalog separation of 0.777″ used throughout this test.
* `inputs.csv` gives the archive requests, provenance and fixed registration inputs. The WCS corrections dx and dy in pixels come from unrelated continuum sources matched to Euclid. Median registration residuals are 0.061–0.078″. The replay uses these measured offsets and the two optical positions as inputs. It does not redo the original blind search, astrometric calibration or Euclid extraction.
* For each block and line take 33 native channels at 1.25 Å spacing on a 17 × 17 grid at 0.2″ per pixel. The grid coordinates increase west and north from the original trial position. Reproduce the input rounding to five significant figures in flux and six decimals in wavelength. Subtract a line fitted to channels 9–19 Å on both sides. Sum residuals within 3.5 Å of the trial center, or 5 Å for blended [O II]. Wavelengths are in air. The four single-line redshifts convert both observed and rest wavelengths to vacuum.
* `measurements.csv` has one row per block and line. Each contains the flattened map in row-major order, the wavelength vector and two signed amplitude spectra. Fit both spatial profiles together at fixed Gaussian width 0.38″ plus a tilted plane to extract the two spectra. The amplitudes depend on the width and can be negative. They are not total fluxes. The reported redshift is the mean of the four block means.
* For attribution, fit each map separately with a plane and one nonnegative Gaussian at either catalog position. Vary sigma from 0.20″ to 1.00″ in 0.02″ steps. Record the ratio of unweighted squared residual sums at catalog centers, then compare the worst result for 3648 against the best for 3647 across the original positions and 16 shifts at 0.12″ radius. These ratios compare two models of equal complexity. They are not probabilities or limits on light from the other position.
* `controls.csv` follows the same row order. Use four times the difference in mean sideband images with either sign as a background for artificial Moffat sources. The injected peak equals the corresponding measured map maximum. The assumed FWHM is 0.8″ and beta is 2.5. Compare the nominal fits. The two signs share pixels and only one amplitude per map was tested. This checks for location bias at the observed strength, not completeness.
* The display averages the four continuum-subtracted [O III] 5007 maps after bilinear interpolation onto a common grid, then applies a nonnegative inverse hyperbolic sine stretch. Fits use the signed native samples.
