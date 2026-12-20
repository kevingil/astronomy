# SMACS J0723, module A

[Protocol](protocol.md) · [Fixed list](trials.csv) · [Validation](results.csv) · [Catalog distances](matches.csv)

**No isolated new galaxy passed.** Forty of 41 positive trials and 15 of 46 negative trials repeated in reserved exposures. These are pattern matches. Multiple assignments can come from one source. The detector positions and the dispersed light from neighbors recur in the later exposures.

Of the 40 positive repeats, 39 are within 0.118″ of entries in [three NIRCam catalogs](cameras.csv). Five, including trials 4, 24, 37, 41 and 50, have Hβ scores above 1 in all four groups. Their proximity to catalog positions and the ease of repeating spurious patterns prevent a new object claim. No redshift is adopted from this search.

## The one apparent exception

![Trial 57 on the diffraction spike](stamp.png)

Trial 57 at 110.820498°, −73.478500° lies 1.127″ from the nearest selected catalog position. It falls on a diffraction spike visible in [three bands](stamp.csv). There is no isolated resolved host at the circle.

![Trial 57 compared across the row and column spectra](spectra.png)

The 3.92733 µm feature would put [O III] at z ≈ 6.842. Hβ at that redshift gives −5.18 and −6.14 in the row groups and +8.67 and +8.99 in the column groups. The spectra contain many other peaks. The agreement at two trial wavelengths does not identify an oxygen doublet. The plots show filtered scores, without flux calibration. The two orientations fall on different contaminating spectra.

## Method and checks

This search pairs line peaks across perpendicular dispersions without first requiring a catalog position. The [geometry](geometry.py) uses first-order trace coefficients from the public ASDF metadata. It estimates the sky position from the two cross-trace coordinates, then solves for the wavelength that best reconciles the two along-trace coordinates. Discovery stacks use an approximate 4.35 µm registration before individual exposures are sampled at the predicted wavelengths. The [reference spectrum](calibration.csv) of pipeline source 3019 agrees with the polynomial model to within 0.007 nm over the tested channels. That measures implementation agreement on one slit, not absolute accuracy elsewhere.

In [16 separate exposures](../SMACSPROTO-inputs.csv) from one visit, the row groups were observed 11 May 2024 and the column groups 12 May. Each orientation contributes four exposures to [discovery](early.csv) and four to [replication](late.csv). These groups share dither patterns. Sky and detector effects remain correlated. The [manifest](freeze.sha256) was written before later scores were measured.

| Discovery stage | Row positive | Row negative | Column positive | Column negative |
|---|---:|---:|---:|---:|
| Initial zero fill | 1,306 | 17,503 | 591 | 19,210 |
| Coverage weighting | 794 | 1,429 | 649 | 1,157 |

The [pilot](pilot.py) zero-filled invalid pixels before smoothing. The [negative peaks](density.csv) were widespread. In two [sample strips](pixels.csv), about 96% of the pixels below −5 were within two pixels per axis of missing or zero values. The pilot also stopped on an inconsistent CSV schema before validation. The revised code uses coverage-normalized Gaussian smoothing and a separate table for selected trials. All 16 science hashes match the first run. Negative controls remain common, so no global significance or number of galaxies is inferred.

## Replay

Run `python check.py` offline. In a fresh scratch copy with parent manifests and cached FITS headers and tails, use the commands below. Skip the early scan if retaining the original manifest. The [launcher](run.py) ran discovery once all eight initial filters were ready. For the historical pilot run `python pilot.py` separately with its two CSV outputs renamed to `pilot-early.csv` and `pilot-late.csv` before running `python diagnose.py` and `python pixels.py`.

```sh
python prep.py
python scan.py early
sha256sum -c freeze.sha256
python scan.py late
python compare.py
python camera.py
python catalogs.py
python evaluate.py
python direct.py
python check.py
```
