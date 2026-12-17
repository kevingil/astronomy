# Replay and audit

Use the environment of the [parent survey](../) and its header and dispersion caches. Run `python check.py` offline. The following commands are for a scratch copy. To generate new trial lists set aside the original manifest first. To reuse the original discovery, skip the early scan and verify the manifest before sampling the other groups. The original [launcher](run.py) processed each group as soon as its inputs were ready.

```sh
python overlap.py
python prep.py
python scan.py early
sha256sum -c freeze.sha256
python scan.py late
python scan.py visit
python compare.py
python camera.py
python catalogs.py
python direct.py
python prior.py
python field.py
python second.py
python raw.py
python pairraw.py
python native.py
python shape.py
python psf.py
python joint.py
python injections.py
python hst.py
python alma.py
python programs.py
python pipeline.py
python extracted.py
python segment.py
python continuum.py
python continuum_plot.py
python deblend.py
python coverage.py
python check.py
```

The [coverage grid](overlap.csv) samples the common module A area. [Early](early.csv), [reserved](late.csv) and [later-program](independent.csv) hashes record distinct science arrays. The [strips](strips.csv) contain the byte ranges for remeasurement. [The exposure list](../REBELS-25-inputs.csv) also includes module B of 6480, which was excluded. The [MAST cone](pair-query.csv) returned [additional products](pair.csv). Photometry uses only public images. Local cutouts, the papers and numerical caches are excluded from Git.
