# J0224 west in the ASPIRE grism

> **Follow-up on 18 December 2026.** The [western peak matches LE3](../../surveys/assessment/west/). Keep this earlier assessment as research.

[Protocol](protocol.md) · [Exposure strips](frames.csv) · [Quasar registration](qso.csv) · [Measurements](scores.csv)

**The combined 2022 data favor the predicted oxygen lines. The split test fell short.** The six NIRCam dithers of 11 August 2022 are a single observation from program 2078, separate from both 2024 NIRSpec visits. The original position and redshift come from [the NIRSpec investigation](../). The quasar is about 27 detector pixels away across the dispersion direction. Its continuum location is within 0.16 pixel of the prediction on every dither.

![Registered slitless spectra at the predicted wavelengths](test.png)

The circles mark zero offset. Positive residuals are red. The rows show the first three, last three and all six dithers. Vertical positions are cross-dispersion detector pixels. Values are relative to the local scatter after filtering. They cannot be compared directly with published survey signal-to-noise cuts.

| Group | [O III] 5008 | [O III] 4960 | Hβ |
|---|---:|---:|---:|
| First three | 4.36 | 2.67 | 0.00 |
| Last three | 1.06 | 1.64 | −3.24 |
| All six | 5.35 | 2.62 | −1.66 |
| All six before registration | 4.90 | 2.57 | −1.69 |

The last three have a stronger local maximum at a displaced pixel. The fixed threshold of 2 controls the decision. Median stacking is nonlinear, so combined scores need not be averages of the two halves. Faint emission, residual background and slitless overlap are difficult to separate. This does not establish a resolved host.

## Priority and replay

[Queries](queries.csv) and [returned records](matches.csv) cover DataCite, Zenodo and INSPIRE. The [Prieto-Jiménez dataset](https://doi.org/10.17909/9z3n-8k88) explicitly references J0224 and 4528. Its description does not specify the western location. A [conference presentation](https://doi.org/10.5281/zenodo.18804909) returned by the search has no explicit J0224 or 4711 in the extracted text. This does not exclude unpublished identifications. [ASPIRE](https://arxiv.org/abs/2602.04979) studied this field with these grism observations. Detection in their public exposures makes comparison with their actual object list especially important.

From this folder run `python lookup.py`, `python footprint.py`, `python trace.py`, `python frames.py` and `python measure.py` in order. Use `python priority.py` and `python talk.py` to refresh literature checks. The [module A dispersion calculation](../../surveys/more-muse/j0100/compare.py) was checked against a calibrated J0100 spectrum using the same reference file. This extraction uses a local background and continuum estimate without full pipeline error propagation.
