# Ultra Deep Field · JWST program 7336

**Recovered a known galaxy.** The only [discovery prediction](trials.csv) from the two first visits is 0.113″ from [JADES-GS NS 18090](known.csv). Its cataloged spectroscopic redshift is 4.775624 ([2023ApJS..269...16R](https://ui.adsabs.harvard.edu/abs/2023ApJS..269...16R)). The blind [O III] estimate was 4.77648. The offset is less than one wavelength pixel. The two [F200W detections](matches.csv) are within 0.08″. This source is excluded from the novelty search.

## Why it failed the reserved test

The [protocol](protocol.md) split four visits over two dates. Within each exposure, modules A and B observed simultaneously. The [reference spectra](calibration.csv) agree within 0.062 nm in the channels checked. The [original test](results.csv) failed in both reserved directions. The early scores for 5008 were 7.30 and 10.18. The late scores were 0.02 and 0.24. These are filtered contrasts.

The initial [coverage calculation](coverage.csv) checked whether the dispersed lines fell on the detector. It overestimated usable sky coverage. At the known galaxy, three later module A row exposures recover 5008 with [contrasts](projected.csv) of 9.29, 6.56 and 7.56. The fourth and the four simultaneous module B projections have little signal. The module B direct positions are 511–791 pixels outside the image. In the later column visit all four direct positions are 346–631 pixels outside. Wavelength agreement within extracted spectra does not establish that off-field sources reach the detector. The original negative test is therefore inconclusive about the galaxy's signal. It remains recorded as a failure.

## More conservative search

The [revised footprint](footprint.csv) requires the direct positions on the detector. This conservative cut can lose real sources near the boundaries. At 2.893 µm the sampled area with at least two qualifying detector positions per visit falls to zero. Combining visits yields about 2.29 square arcminutes with four or more positions per axis. The [exploratory split](split.md) used odd dithers to search, with even dithers reserved for follow-up. [No signed trial](split.log) passed the discovery cuts. These reused observations cannot supply a new independent test.

## Reproduction

Run `python check.py` offline. In a scratch copy with the [parent survey](../) header and model cache, use the sequence below. The [catalog checks](prior.csv) include SIMBAD and NED. Five VizieR requests failed. The SIMBAD record and both direct-image matches suffice to close the novelty question.

```sh
python overlap.py
python compare.py
python prep.py
python scan.py
sha256sum -c freeze.sha256
python validate.py
python camera.py
python catalogs.py
python prior.py
python match.py
python debugtarget.py
python footprint.py
python split.py > split.log
sha256sum -c split.sha256
```

[Exposure headers](../HUDF-WFSS-Center-inputs.csv) and [first](early.csv) and [second](late.csv) hashes permit an audit of the split. The [manifest](freeze.sha256) predates measurement of the reserved visit scores. The exploratory [split manifest](split.sha256) records the completed rerun. No even-dither validation was needed.
