# SPT J0421−4845, northern pointing

The only [discovery peak](trials.csv) repeated in the [later observations](tests.csv).
The z ≈ 0.3466 grid position is 0.103″ from HST WFC3/IR segment 490.
The direct images show one elongated galaxy there. **There is no evidence
of a separate new host.** The redshift is a screening estimate.

![Trial 0 and the direct image counterpart](repeat.png)

The orange circle marks the search position. Cyan markers show Webb
F150W2 catalog entries. The 4″ image combines F150W2 in red and Hubble
F814W in blue. West is right. See the [field](field.png) for context.

The [12 raw exposures](muse.csv) are distinct from the [southern ones](../south/muse.csv).
The direct images and [catalogs](catalog.csv) overlap both fields.
Three [early blocks](discover.csv) supplied discovery data and three
[later blocks](validate.csv) supplied validation. The [protocol](protocol.md)
and [manifest](freeze.sha256) record the selection. At fixed channels for
[O III] 5007, [O II] and Hβ the later scores were 25.58, 20.67 and 10.46.
All three were positive in each later block. These scores are search
statistics with correlated noise.

The first [early shift](early-offsets.csv) hit the 12-pixel registration
bound. A [wider fit](wide.csv) to the same continuum tile increased
the correlation from 0.529 to 0.678. The northward shift increased
from 2.40″ to 2.74″. Refiltering the six [original tiles](revised.csv)
with that shift returned the [same position and redshift](revised-tests.csv)
with score 25.60 versus 24.97. This is a sensitivity test using the
same exposures. The [later shifts](late-offsets.csv) were interior.

## Reproduction

Use the [southern imaging catalogs](../south/) in the cache and the
parent ESO and MAST tables. Run from here. In a clean scratch copy
without a manifest, insert `python screen.py early` after streaming.
The original search used the [stage launcher](../leda/automate.py).

```sh
python prepare.py
python camera.py
python stream.py
sha256sum -c freeze.sha256
python screen.py late
python check.py
python wide.py
python sensitivity.py
python display.py
python -c 'import gather,align; align.show()'
```
