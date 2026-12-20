# SPT-CLJ2040-fieldW · second pointing

**All five positive repeats have plausible catalog counterparts.** The strongest oxygen system on the screening grid lies 3.04″ from the closest Legacy Surveys DR11 entry. The later line positions are within 0.15″ of Hubble or Webb entries. A wider or shallower catalog alone would have made it look unusually isolated.

![Three locations of positive repeats on the two Webb bands](footprint.png)

The turquoise boundary encloses the 22.4″ search square. The inner circle marks the excluded 3″. Orange circles mark three unique grid locations. The northern one shows diffraction spikes and accounts for three incompatible carbon patterns.

| [Fixed tests](protocol.md) | Positive repeats / trials | Negative repeats / trials |
|---|---:|---:|
| [Optical](tests.csv) | 2 / 2 | 3 / 5 |
| [Blue](blue-results.csv) | 0 / 0 | 0 / 0 |
| [UV](uv-results.csv) | 0 / 2 | 1 / 3 |
| [Carbon](carbon-results.csv) | 3 / 6 | 3 / 6 |

The [24 signed predictions](cross.csv) use the first three blocks. Three further blocks, 21 days later, tested them without moving the positions. Each retained its own assigned wavelengths. Of the 15 [later line positions](fitted.csv), every one lies within 0.20″ of a Hubble or Webb entry. Optical 0 near z ≈ 0.4366 matches ACS F814W 501 or NIRCam F150W2 410, depending on the line. Optical 3 near z ≈ 0.35 is 0.093″ from Hubble F140W 252 at its original position. The three carbon fits sit near Hubble F110W 332. They do not support three different galaxies. Redshifts here are screening hypotheses.

The [first](early-offsets.csv) and [second](late-offsets.csv) nights gave DR11 image registration correlations of 0.476–0.495. A [direct image comparison](registration.csv) between DR11 and Webb had weak correlations and band-dependent shifts. For [catalog positions](anchors.csv) with nearest matches within 0.4″, median distances to the two Webb lists are 0.063″ and 0.058″. No additional shift was applied. The [ten catalogs](space.csv) use the [same products](../spt-west/cameras.csv) as the eastern pointing. The [Webb image strips](webb-images.csv) were requested separately.

## Replay

Use the parent environment and the eastern pointing's direct catalog cache. The [12 raw frames](muse.csv) were checked in that pointing's initial inventory. The science tiles are processed in memory. [First](discover.csv) and [second](validate.csv) records retain the input and filtered hashes. Each group is processed separately and the manifest checked before scoring the second. Use a scratch copy for the full rerun because catalog services may change. The audit runs offline.

```sh
python setup.py
python mast.py
python light.py images
python registration.py
python anchors.py
python run.py
python results.py
python check.py
```
