# SPT doublet search

[Protocol](protocol.md) · [Trials](trials.csv) · [Repeat scores](results.csv) · [Native profiles](profiles.csv)

The strongest isolated three-group recovery is **central trial 3**, the previously investigated [inner feature](../../research/spt0411-inner/). The fitted [O II] separation of 5.49 Å agrees approximately with the predicted 5.36 Å. This is a useful recovery control. Its identity as a separate galaxy remains open. **No additional isolated galaxy is established.**

| Field | Positive tests | Positive repeats | Negative tests | Negative repeats |
|---|---:|---:|---:|---:|
| Northeast | 93 | 65 | 130 | 109 |
| Central | 57 | 39 | 79 | 53 |

Several lines are broad enough to trigger both doublet positions. The very high rate of negative repeats also includes absorption and continuum artifacts. The scores cannot be used as Gaussian probabilities. This search reused the [northeast](../spt-ne/) and [central](../spt-core/) data. The manifest preserves the discovery selection for replay. Both data sets had already been examined in other tests.

## Native checks

For 22 positive repeats farther than 0.6″ from both the existing catalog sample and the DR11 brick positions, we extracted spectra in 0.6″ apertures with a local sky annulus at 1.0–1.6″. The plots show separate early and late spectra and a combined constrained doublet fit in black. Local scatter normalization is independent for each curve. The model allows a separation within 1.7 Å of the prediction. A result at the fit boundary provides little support. The improvement column gives the decrease in squared residuals relative to a single Gaussian on this scale. It does not include correlated noise. Trial 127 northeast, for example, lies at the location of the [trial 116 oxygen emission](../spt-ne/) and reaches the separation boundary. Central trial 26 has little support in the ancillary lines.

![Northeast trial profiles](spt-ne.png)

![Central trial profiles](spt-core.png)

The early and late columns follow [O II] 3726 and 3729, [Ne III] 3869, Hδ, Hγ, Hβ, [O III] 4959 and 5007 in air. The support column starts at [Ne III] and uses fixed 1.6 Å Gaussian weights on the native aperture spectra. Values of nan indicate missing coverage. Use the existing SPT caches with the Python environment from the northeast report. Run from this folder in a scratch checkout without the historical freeze file for a new discovery pass.

```sh
python doublet.py
sha256sum -c freeze.sha256
python profiles.py
```
