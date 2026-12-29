# Additional multi-night MUSE fields

The [UDS analysis](uds/) used PRIMER and seven disjoint [MUSE blocks](uds-muse.csv). The [MAST footprint search](uds-mast.csv) found usable imaging not identified by the earlier pointing-center inventory. Footprint overlap must be checked in the image pixels.

The northern J0100 overlap has [four individual blocks](north-muse.csv) and [program 1243 images](north-mast.csv). [The cone query](north-mast-query.csv) also returns nonpublic data that were not used. The register includes an earlier search north of J0100 with detections near z = 0.80796 and 0.69404. Check overlap before treating any detections in this field as new.

Use `python survey.py` here after the [multi-night query](../../spt-ne/shortlist.py) has been cached. This fetches central spectrum samples and observation metadata for both fields.

## Extended inventory and field decisions

[Depth ranking](rank.csv) · [ESO metadata](eso.csv) · [Hubble and Webb records](images.csv) · [MAST queries](footprints.csv)

The [ESO release query](eso-query.csv) returned 1,247 MUSE rows from 1 October 2025 through 16 December 2026. We grouped products by target, limited centers to 6″ from each group's median center and retained groups with at least three products on at least two UTC dates. For repeated numeric observation IDs we kept just the longest product per ID and recalculated the date split. This conservative step can discard genuine observations when an ID spans several dates. The result is a planning list. Only direct checks of the PROV identifiers establish exposure independence.

The [initial list](groups.csv) contained 88 groups. In the 85 that still have two or more dates after ID deduplication, 27 have overlapping public NIRCam and HST imaging, one has NIRCam only and 14 have selected Hubble imaging only. We counted ACS/WFC, WFC3/IR and WFC3/UVIS for Hubble. Other instruments may still have coverage. Six requests timed out, including two [repeat requests](retry.csv). Their imaging counts are blank in the ranking. The [unfiltered summary of results](overlap.csv) uses zero for unavailable counts and preserves the error field. The overlap search used 3.6″ cones around field centers. Confirm actual pixel coverage and account for repeat products before using the images.

| Field | Disposition |
|---|---|
| [UDS](uds/) | Seven verified blocks. The apparent pair near z = 0.63 traces one elongated source. |
| [LEDA 74840 / FCC 224](leda/) | Five positive repeats, all close to Hubble entries. |
| [SPT0421 south](south/) | The large-offset triggers are affected by the wings of a brighter source. |
| [SPT0421 north](spt-north/) | One repeat at z ≈ 0.3466 coincides with Hubble segment 490. |
| [J0100 southwest](j0100/) | The strongest single line repeats away from a bright neighbor. Hubble and Webb follow-up leaves the identification open. |
| [LRD-2](lrd2/) | Five optical repeats with Webb matches. Four ultraviolet predictions failed the three-line test. |
| [Carousel Lens](des0603/) | [O III] and Hβ support z ≈ 0.4956 beside a more distant arc. Hubble and Euclid recover a faint knot. Shape and identity remain open. |
| [Quasar lens](erass/) | Calcium absorption near z ≈ 0.770 at the brighter central peak. |
| [SPT-CLJ2040 fieldW](spt-west/) | Four repeats near Hubble entries. |
| [SPT-CLJ2040 second pointing](spt-west-b/) | Five repeats near Hubble or Webb entries. |
| [LRD-1](lrd1/) | Three optical repeats. Wider maps put all three oxygen centers within 0.12″ of Webb entries. |

The ranking maximizes the smaller total exposure on each side of a chronological split. A field-specific protocol may choose a different split. The [audit](audit.py) checks metadata and accounting offline. Use the following commands here in a scratch checkout to update the inventory. The wider releases and primary footprint searches are independent of the initial two-field samples.

```sh
python releases.py
python footprints.py
python retry.py
python rank.py
python audit.py
python uds/check.py
python leda/check.py
python south/check.py
python spt-north/check.py
python j0100/check.py
```

The [six-night](spt-west/) and [two-night](spt-west-b/) searches separate 26 distinct MUSE exposures that share one target name. [Additional exposure checks](preflight/) cover two targets at different pixel scales.

[ESO 399-20](eso399/) combines 38 distinct MUSE exposures with Hubble imaging. Three gas peaks pass the central test. No positive wide-field trial repeats.
