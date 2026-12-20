# Searching without an imaging catalog seed

The [SMACS test](smacs/) uses perpendicular slitless spectra to solve jointly for sky position and wavelength. The two directions provide different views of overlapping spectra. Repeated detector positions and common sources of contamination still require control tests.

The [MAST inventory](observations.csv) returned 10,871 public JWST NIRCam grism records. There are 324 with observation and target identifiers matching the selection in [pairs.py](pairs.py). We paired row and column observations in the same filter with centers separated by at most 20″. The [89 combinations](pairs.csv) use 83 distinct archive IDs and 16 distinct column-target labels. In 86 combinations the reported time intervals are disjoint. A target label may cover multiple visits or a mosaic and the center can fall between detectors.

| Field | What the exposure headers show |
|---|---|
| [SMACSPROTO](SMACSPROTO-inputs.csv) | In one visit, eight exposures per direction per module. The first [module A test](smacs/) uses 16. Module B has a distinct footprint. |
| [HUDF](hudf/) | A known JADES galaxy revealed a coverage error. No candidates passed the revised dither search. |
| [Abell 370](a370/) | The sole Hα repeat falls on a Gaia foreground star. None of nine offset positions repeated. |
| [REBELS-25](rebels/) | Two peaks near z ≈ 7.074. The northern one failed a reserved test in program 6480. Its stellar extent and identity remain open. |

There are 160 distinct background-subtracted filenames across these fields. Simultaneous modules do not supply independent observing dates. Headers retain the visit, detector, direct-image coordinate transform, start and end times, and wavelength reference. The [range reader](inputs.py) stores only selected bytes locally. Use the actual object length if an archive metadata size is stale, as required for one SMACS dispersion model.

Run `python check.py`, `python smacs/check.py`, `python hudf/check.py`, `python a370/check.py` and `python rebels/check.py` offline. For a fresh inventory, run from this directory in a scratch checkout.

```sh
python inventory.py
python pairs.py SMACSPROTO HUDF-WFSS-Center REBELS-25 A370
python inputs.py SMACSPROTO HUDF-WFSS-Center REBELS-25 A370
python models.py SMACSPROTO HUDF-WFSS-Center REBELS-25 A370
```
