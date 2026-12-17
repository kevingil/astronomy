# GS347 off-target MUSE search

[Protocol](protocol.md) · [Frozen list](trials.csv) · [Later-night results](tests.csv) · [Native fits](refined.csv)

Five MUSE blocks totaling 18,131 seconds include ten distinct exposures on four nights. All three positive multi-line trials repeated in the [later data](validate.csv). Eight of twelve negative trials also repeated, so a match alone does not establish a source. The three positive sites have nearby entries in the [Webb catalog sample](catalog.csv). **No separate new galaxy is established.**

| Trial | Approximate [O III] gas redshift | Distance from fitted [O III] centers to nearest Webb entry |
|---|---|---|
| 0 | 0.34325 | 0.013–0.074″ |
| 1 | 0.45667 | 0.288–0.416″ |
| 2 | 0.76177 | 0.055–0.187″ |

![JWST three-band view of trial 1](trial1.png)

The orange circle marks the gas position near 53.07786°, −27.86384°. Cyan crosses mark Webb catalog centers. Axes are arcseconds with north up and west right. This is the largest offset of the three. Direct [images from program 1210](image-inputs.csv) place the emission on an elongated source. Its offset is insufficient evidence of a distinct host. The quoted redshifts are follow-up fits to gas, with no claim of measurement priority.

The search used the [first two nights](discover.csv), excluded the central 3″ and scanned to ±11.2″ in each direction. [Early](early-offsets.csv) and [late](late-offsets.csv) positions use the F115W catalog of program 1210. [Seven imaging catalogs](webb.csv) yielded 4,391 rows within 30″, including repeated measurements of the same sources. [MAST metadata](mast.csv) include 13 NIRSpec MSA and five NIRCam grism records. The pointing alone cannot establish an extracted spectrum. Some metadata refer to nonpublic observations. Only public data were used.

Run the [field shortlist](../spt-ne/shortlist.py) from its folder first. Use the northeast Python dependencies. From this folder run the following commands in a scratch checkout. For an existing frozen list, verify the manifest and skip the early step. For a fresh early pass, keep the historical list and manifest separately.

```sh
python inventory.py
python webb.py
python cubes.py
python screen.py early
sha256sum -c freeze.sha256
python screen.py late
python refine.py
python image.py
```

The [MUSE samples](muse.csv) establish provenance and finite data near the center. The [MAST cone](mast-query.csv) uses a radius of 1.8″. [Release search](../spt-ne/multinight-requests.csv) and sky coverage are sample selections, not an all-sky survey.
