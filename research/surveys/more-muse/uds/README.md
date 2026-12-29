# UDS field around the LRDs pointing

[Selection](protocol.md) · [Early tests](trials.csv) · [Later observations](tests.csv) · [Native fits](refined.csv)

**Six of seven positive trials and four of ten negative controls repeated. No distinct uncataloged galaxy was established.** The 28 raw exposures span six UTC dates, totaling 17,165 seconds in seven [MUSE blocks](muse.csv). The first three blocks supplied the tests. Four blocks on three later dates supplied the validation data. None of these totals includes the combined archive product.

![PRIMER view of the seven positive trials](direct.png)

These are [PRIMER images](images.csv) from Webb program 1837. Blue, green and red represent F115W, F200W and F356W. Orange circles mark trial coordinates and cyan crosses show [catalog entries](catalog.csv) in four filters, including repeat measurements. North is up. West is right. All panels are 5.4″ wide.

| Trial | Result |
|---|---|
| 0 | The gas falls on a large edge-on system near z ≈ 0.7146. |
| 1 and 2 | The peaks at z ≈ 0.6288 and 0.6299 flank a single bright elongated galaxy. The catalog offsets alone would be misleading. |
| 3 and 5 | The emission near z ≈ 0.803 spans several positions in a structured system. The median [O III] centroids land within 0.27″ and 0.13″ of catalog entries. |
| 6 | The third predicted line fell to 0.50 in validation. The position is at the edge of the search grid. |
| 14 | The z ≈ 0.626 interpretation overlaps the z ≈ 0.803 system in projection. The [O III] center is close to an existing Webb entry. A separate uncataloged host is unsupported. |

## Why two peaks can look like two galaxies

![Oxygen velocity changing along an elongated galaxy](gradient.png)

[Oxygen spectra](gradient.csv) sampled every 0.2″ show a velocity gradient across the galaxy containing trials 1 and 2. Later observations change from about +141 km/s to −138 km/s between offsets −1.2″ and +1.2″. This is consistent with internal motion. A unique dynamical interpretation would need more information. The apertures overlap. Cyan circles show exploratory local fits above three times the sideband scatter. The first fixed-center fit clipped velocities at ±110 km/s. The plotted fits initialize on the brightest channel within ±275 km/s. The validation scores and original trial positions were unchanged.

## Reproduction

Use the [GS347 environment](../../../gs347/) and cached multi-night ESO query. Run the inventory script from the parent folder to refresh the [MAST cone](../uds-mast-query.csv) and [pointing records](../uds-mast.csv). Keep the seven selected rows in muse.csv fixed for a replay. The [early](early-offsets.csv) and [late](late-offsets.csv) registration shifts are in native 0.2″ pixels. Median registration residuals range from about 0.05″ to 0.10″. The scan samples the central ±11.2″ square outside a radius of 3″. The two halves are disjoint by raw identifier. Sky and continuum residuals can recur even across dates.

```sh
python check.py
python gather.py
sha256sum -c freeze.sha256
python screen.py late
python refine.py
python direct.py
python gradient.py
```

For a fresh discovery run use `python screen.py early` in a scratch directory with no historical manifest. The [discovery](discover.csv) and [replication](validate.csv) logs specify the science hashes and ESO cutout URLs. The archive spectra use air wavelengths. Direct imaging and native line fits were used for follow-up only.
