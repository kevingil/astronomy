# Rest-frame blue lines in SPT J0411

[Selection](protocol.md) · [28 frozen trials](trials.csv) · [Repeat scores](results.csv) · [Aperture fits](profiles.csv)

**No new host identified.** Requiring [O II] and two weaker transitions
at the discovery stage recovered the previously examined inner system.
Five positive and five negative trials repeated. Correlated sidebands and
the reuse of these data limit any statistical inference.

| Pointing | Positive repeats / trials | Negative repeats / trials |
|---|---:|---:|
| Northeast | 0 / 4 | 3 / 7 |
| Central | 5 / 9 | 2 / 8 |

![Native spectra and Euclid field](profiles.png)

At left, the two observation pairs are shown separately at the three
predicted wavelengths. The horizontal coordinate is the difference
from the prediction. Vertical units are local scatter. The 0.6″
aperture is shown on Euclid VIS at right with a local stretch. Sky
residuals remain, particularly near Hγ. West is right.

- Central 4, 5 and 9 have resolved doublets near z ≈ 0.922. Their
  positions are within the [inner system](../surveys/ab/decision/). Trial 4
  lies 2″ from trial 5. Its [Ne III] score falls to 0.23 in the
  later local aperture. Neither the number of galaxies nor the
  connection between the two brighter regions is established.
- Central 12 and 15 occupy the same grid cell, within 0.1″ of
  a catalog position. The proposed z = 1.2028 doublet fits worse
  than a single profile and hits the parameter bounds. At z = 0.8904
  the broad feature gives only a small improvement when fit as a
  doublet. Both redshift assignments remain unreliable.

In the score vectors, the order is [O II] 3726, 3729, [Ne III] 3869,
H8/He I, Hδ, Hγ and Hβ. Missing channels receive zero. The native
profile table gives the last five scores, using NaN outside coverage.
The doublet improvement is the difference of squared residual sums
in scatter units. No probability is inferred.

Use the registered [northeast](../spt-ne/) and [central](../spt-core/)
caches with all four blocks. Run `python check.py` offline. In a
scratch copy without the manifest, run `python scan.py` followed by
`python inspect_blue.py`. The manifest guards selection and prediction
against edits. The native fits are exploratory.
