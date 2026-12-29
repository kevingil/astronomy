# SPT-CLJ2040-fieldW · six-night pointing

**No isolated repeat.** Two adjacent pointings share the same ESO target name. The [eastern one](muse.csv) has 14 raw MUSE exposures in seven products. The ID 4017755 occurs twice with distinct raw frames. Both instances belong to the reserved data. The [other pointing](b-spectra.csv) has 12 different exposures. The [subsequent search](../spt-west-b/) found no isolated repeat.

[Protocol](protocol.md) · [Discovery blocks](discover.csv) · [Reserved blocks](validate.csv) · [Optical tests](tests.csv) · [UV tests](uv-results.csv) · [Direct counterparts](associations.csv)

![Repeated optical predictions on Webb imaging](field.png)

Orange circles mark optical grid positions on [two Webb images](webb-images.csv). Reference positions used the [DR11 catalog](catalog.csv) during the search. A smaller [archive query](archive.csv) recovered [Webb and Hubble products](mast.csv) after previous timeouts. The [nearby source lists](space.csv) come from ten [catalogs](cameras.csv). Four additional HLA name variants returned errors. Two Legacy viewer catalog requests and the initial ESA Webb request returned HTML. Only the i-band image of the DR11 FITS cutout was used for the registration. The [Tractor table](tractor.csv) supplied the actual DR11 positions.

Of eight positive and eleven negative optical predictions, four positive and seven negative patterns repeated. [Centroid measurements](centers.csv) on the four positive repeats put all twelve later peaks within 0.20″ of an existing Hubble position. This includes trial 0 near z ≈ 0.8538. The fits for 13 and 16 hit a parameter limit and 16 is also at the edge. Repeated scores near bright continua can be produced by spectral structure. The three low-redshift templates are unreliable assignments.

The positions with the largest offsets failed. Optical trial 14, 0.95″ from the nearest space catalog entry, scored 0.65 in one of the three reserved lines. UV trial 8, 2.55″ away, fell from 5.51 to 0.45 at 6295 Å. None of nine ultraviolet predictions repeated. The additional blue-line search yielded no predictions.

## Replay

Use the parent research environment in a scratch copy. Run the commands below in order, skipping discovery if using the archived predictions. The image queries are logged separately from the spectral split. Use the saved catalog subset when checking hashes if a later catalog release changes the input. The full grids are disposable. The verification command runs offline.

```sh
python prepare.py
cp a-spectra.csv muse.csv
python imaging.py
python tractor.py 0917m447
python stream.py early
python run.py early
sha256sum -c freeze.sha256
python staging.py
python run.py late
python archive.py
python mast.py
python camera.py
python counterparts.py
python check.py
```

The optional [advance pass](advance.py) filled the last two discovery tiles while the earlier ones were processed. The standard stream command also fills all six tiles on its own. Published URLs and science-array hashes support replay. Archive availability and catalog names may change.
