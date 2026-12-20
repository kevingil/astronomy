# LRD-2 outskirts in Abell 2744

**No secure new object.** Five positive optical predictions repeated. The strongest fitted line in each case falls within 0.19″ of a prior Webb entry. The one ultraviolet prediction well away from the Webb entries failed on later nights.

[Protocol](protocol.md) · [Predictions](trials.csv) · [Fixed tests](tests.csv) · [Fitted line centers](centers.csv) · [Catalog associations](cross.csv)

![Five positive repeats marked on two Webb images](footprint.png)

Orange circles show the positive grid positions. Cyan outlines mark the search square and the excluded central 3″. The same patch of sky can contain several candidates with different redshifts.

## Optical results

| Trial | Approximate z | Grid to nearest Webb entry | First ranked line | Fitted center to nearest entry on later nights |
|---|---:|---:|---|---:|
| 0 | 0.1860 | 0.386″ | Hα | 0.050″ |
| 1 | 0.5466 | 0.200″ | [O III] 5007 | 0.055″ |
| 2 | 0.3018 | 0.158″ | Hα | 0.176″ |
| 3 | 0.8452 | 0.169″ | [O III] 5007 | 0.121″ |
| 16 | 0.3144 | 0.421″ | Hβ | 0.060″ |

These redshifts come from a screening grid. The local Gaussian fits are exploratory. Trial 0 lies at the grid edge, where fitting is one-sided. The nearest catalog band and label can change after recentering. Trials 1 and 3 are close on the sky and have different line systems. Trial 16 has an apparent offset in the initial grid, but both Hβ and [O II] peak within 0.07″ of catalog positions. There were also **seven negative repeats** among 13 negative predictions, including positions close to the strong positive sources. The signed scores are not Gaussian significance estimates. The [supplementary blue search](blue-results.csv) had no qualifying discovery.

## Ultraviolet search

![Ultraviolet-line predictions on two Webb images](uv.png)

The [additional protocol](uv.md) was recorded after part of the reserved spectra had been prepared. Its predictions were frozen before the reserved scores were measured. None of the four [tests](uv-results.csv) passed in all three lines.

* The 6452.5 and 6647.5 Å peaks have positions and plausible Lyα redshifts consistent with ALT 66302 and 66543. Both main lines repeat strongly, with insufficient supporting ultraviolet lines.
* The 6390 Å peak coincides with trial 16. Hβ at z ≈ 0.3144 accounts for this feature.
* The 6358.75 Å position is 1.76″ from the nearest of the four Webb catalog subsets. Its signed contrast fell from 5.04 to 1.91 and the two predictions for ultraviolet emission scored 0.16 and −1.09. No secure redshift or independent stellar host follows.

[ALT DR1](https://zenodo.org/records/13871850) contains [74 entries](alt.csv) within 30″. At the one ALT position inside the square with a reported redshift below 1.4, the [fixed optical scores](recovery.csv) are weak. ALT 67347 has a single reported line. This comparison illustrates that the selection can miss published objects. The paper on [A2744-45924](https://arxiv.org/abs/2505.09542) uses the same ESO program. It does not establish the identity of every offset peak. The [literature records](references.csv) and [SIMBAD subset](simbad.csv) are additional checks.

## Reproduction

The [seven MUSE blocks](muse.csv) contain 28 distinct raw exposures over five observing dates. Four early blocks supplied the predictions. Three later blocks tested them. A narrow alignment search failed for two blocks. Wider offsets measured against [both Webb images](registration.csv) agree within 0.06″ and were used to recenter the ESO requests with F070W as reference. There are six spectral tiles per block. The [first](discover.csv) and [second](validate.csv) tables retain science and grid hashes.

Run `python check.py` offline. From a fresh scratch copy using the original parent inventory, run the following sequence. The image and spectroscopy caches are outside the repository.

```sh
python prepare.py
python camera.py
python diagnose.py
python checkshift.py
python context.py
python papers.py
python alt.py
bash run.sh
python uv.py early
python uv.py late
python cross.py
python recovery.py
python centers.py
python field.py
python uv_images.py
python check.py
```

The original UV discovery list was generated during preparation of the later tiles. Retain [the first manifest](freeze.sha256), [the second](blue.sha256) and [the UV manifest](uv.sha256) separately when reproducing the work. The two large shifts affect blocks 3981550 and 3981565. The reported separations do not include a full astrometric uncertainty budget. Cluster lensing and unobserved sources preclude a complete census.
