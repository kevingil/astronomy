# Repeat-visit search reproduction

[Report](README.md) · [Selection](protocol.md) · [Carbon prediction](carbon.md)

Run from this folder with Python 3.12, NumPy 2, SciPy, Astropy, requests and Matplotlib. The offline verifier uses the standard library only.

```sh
python verify.py
sha256sum -c freeze.sha256
sha256sum -c carbon.sha256
```

The science arrays and full responses live in the ignored xrayhunt_runs/repeat-ifu folder. The [MAST query](requests.csv) is a snapshot. Refresh inventory.py and pairs.py only for a new sample. Use the saved observations, pair ranking and selected products to reproduce this sample. The 20 combinations are unique pairs, not 20 independent sky fields. SGAS1110, for instance, has adjacent positions.

## Science replay

Use a scratch checkout. Download SCI byte ranges and verify their hashes against [early](early.csv) and [late](late.csv). A reprocessed product can change at the same URL. If science bytes change, preserve both generations and rerun as a new test. The association keyword in the download log is blank. [Visit verification](repeat.py) reads ASNTABLE, VISIT_ID and full time spans from the science headers instead. Non-overlap within each pair precludes shared exposure times. Distinct fields may use overlapping programs.

```sh
python download.py
sha256sum -c freeze.sha256
python repeat.py
python shifted.py
python native.py
python imaging.py
python camera.py
python direct.py
python mirror.py
python stars.py
python empirical.py
python gas.py
sha256sum -c carbon.sha256
python alma2.py
python carbon.py
python verify.py
```

To regenerate discovery from scratch, keep the original freeze and trials separately. In the scratch run without a freeze, use `python line_search.py early` after downloading. The historical analysis used `run_stream.py` to process early data as they arrived. Both call the same function and sort by field index. The downloader staged late data separately. The late test checks the discovery manifest before loading spectra. The selection uses vacuum wavelengths from the cube WCS, SCI in MJy/sr, finite-pixel weights and sideband subtraction. Only SCI was retrieved, so no independent pipeline variance or data-quality mask was applied. The scores are robust contrasts. Bright objects and persistent detector structure can affect both signs.

[Imaging metadata](mast.csv) include observations with no usable broadband image. The [image manifest](images.csv) records cropped NIRCam data and catalog hashes. The control JADES 159717 has an F115W entry 0.23″ from the trial. The western quasar aperture has no such close entry in the three pipeline catalogs. For ALMA, alma.py refreshes metadata, alma2.py retrieves cutouts from the [saved links](alma-links.csv), and [checksums](alma-cubes.csv) identify the five inputs. One small cutout truncates the far edge of the reference annulus. Carbon channels use LSRK frequencies, with no fine reference-frame correction for the optical comparison. Velocity windows are much wider than this correction.

## Prior-work audit

The [first search](queries.csv), [PDF checks](pdf.csv), [GA-NIFS papers](ga-nifs.csv), [additional studies](more-pdf.csv), [target queries](priority.csv), [aliases](aliases.csv), [retries](more-prior.csv), [authors](citations.csv), [study records](author.csv), [DataCite results](doi.csv) and [catalog requests](checks.csv) preserve URLs and response hashes. The paper scripts use pdftotext. The files are historical search logs. Public catalogs and search indexes may change. VizieR did not return a usable western result. The DES and Legacy Survey requests returned HTTP 200 with database errors. Gaia returned only a header. None of these responses demonstrates novelty.

For the additional [velocity test](velocity.md), run `python velocity.py` and `python crosslines.py` after the gas fits. The [slitless analysis](slitless/) has its own replay steps. Run `python slitless/check.py` offline after both.
