# LRD-1 outskirts in Abell 2744

**All three positive repeats lie at the search boundary.** Wider MUSE maps locate their oxygen peaks within 0.12″ of existing Webb entries on both the discovery and the reserved nights. There is no secure separate object in these data.

[Protocol](protocol.md) · [Observations](muse.csv) · [Frozen predictions](trials.csv) · [Optical tests](tests.csv) · [Catalog comparisons](cross.csv)

![Two independent sets of nights for two transitions at each repeated grid position](corners.png)

Each panel spans 5.6″, with west to the right and north up. White crosses mark the frozen positions. Cyan circles show local fits to continuum-subtracted line images. The display scales are independent. The [follow-up fits](peaks.csv) use [36 new cutouts](native.csv) from the same six observations, so these are spatial checks on the original detections.

| Trial | Screening redshift | Nearest entry from grid | [O III] early | [O III] late |
|---|---:|---:|---:|---:|
| 2 | 0.4520 | 0.720″ | 0.063″ | 0.077″ |
| 0 | 0.5338 | 0.231″ | 0.107″ | 0.110″ |
| 1 | 0.2228 | 0.104″ | 0.103″ | 0.041″ |

Trial 2 landed at grid pixel (0, 0), the southeast corner. Its actual peak sits roughly 0.77″ south of that position, close to F150W entry 5278. Both [O II] and [O III] show this shift. Trial 0 has several [Webb entries](catalog.csv) and lies near UNCOVER DR2 46360, for which [SIMBAD](simbad.csv) lists z = 3.2. The lower-redshift line system cannot be assigned to that entry without resolving the association. Its presence alone establishes neither a new galaxy nor an error in the catalog.

The optical test found three positive repeats in four trials and one negative repeat in two controls. [The blue screen](blue-results.csv) selected no trials. All five [UV predictions](uv-results.csv) were negative controls and failed validation. [ALT DR1](alt.csv) contains 73 entries within 30″. Positions in this cluster can include multiple lensed images. No intrinsic size or source distance is inferred here.

![Three grid positions on Webb F070W and F090W](footprint.png)

## Reproduction

Run `python check.py` offline. The [shared code](../lrd2/) uses local preparation and the split in [gather.py](gather.py). The six blocks include 24 unique raw exposures across four dates. The [first three](discover.csv) and [last three](validate.csv) span disjoint nights and share no raw frames with LRD-2. The [manifest](freeze.sha256) fixes all three searches before testing them. For a fresh scratch copy use the repository's astronomy environment.

```sh
python prepare.py
python shared.py camera
python shared.py alt
python context.py
bash search.sh
python shared.py cross
python shared.py centers
python shared.py field
python native.py
python peak.py
python check.py
```

The initial run imported an unrelated screen and stopped before generating predictions. The successful run explicitly loads the LRD-2 screens and regenerated the registration table from the local per-block offsets. The archive queries and original data hashes are preserved. The optical trial table retains original grid separations including the edge effects.
