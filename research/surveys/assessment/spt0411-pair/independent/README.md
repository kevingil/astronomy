# Can independent observations confirm the fainter galaxy?

17 December 2026 · [Prior work](../) · [Candidate report](../../../../../findings/spt0411-pair/)

**No independent confirmation yet.** The original MUSE emission redshift is well measured. Assigning it uniquely to the fainter galaxy still depends on the interpretation of overlapping light. The new Euclid data provide a check with a different telescope, instrument, wavelength range and exposures. They do not isolate the fainter component or establish a repeatable set of lines at its proposed redshift. Keep the candidate designation.

## Independent infrared spectra

We downloaded the ESA Euclid DR1 NISP red grism data via [IRSA](https://irsa.ipac.caltech.edu/Missions/euclid.html). We matched both [IRSA file entries](assoc.csv) to the object identifiers in the actual FITS files. Distances below are offsets on the sky to [Euclid Q1 VIS 3648 and 3647](../../../../../findings/spt0411-pair/skydex/findings/code/spt0411-euclid-pair/optical.csv). The optical peaks are 0.777″ apart.

| Product | Object ID | Signal HDU, zero based | Pointings | From faint | From bright |
|---|---|---:|---:|---:|---:|
| [Deep](deep.csv) | -628033555483169418 | 8560 | 40 | 0.679″ | 0.098″ |
| [Wide](wide.csv) | -628033537483169384 | 2066 | 3 | 0.667″ | 0.110″ |

The FITS observation lists and the individual pointing IDs are disjoint between products. Neither extraction is centered on the faint source. Both draw on a merged object, so even a clear redshift in one spectrum would need spatial attribution. Counts refer to available pointings. Flagged pixels can reduce the usable number at each wavelength. We did not count the deep visits again as independent repeats.

![The wide survey has an apparent peak at Paschen delta. The deep survey shows a dip.](repeat.png)

### What repeated?

We recorded a [wavelength and fit plan](protocol.md) before evaluating the signal values. The six predicted wavelengths fall within or near the edge of the 11,900–19,002 Å grid. The four optical lines used to measure the original redshift are outside this band. These checks therefore use other transitions, whose intensity is unknown.

| Line at z = 0.32046 | Predicted Å | Wide | Deep |
|---|---:|---:|---:|
| [S III] 9071 | 11,978.0 | Edge | Edge |
| [S III] 9533 | 12,588.2 | +2.47 | +1.92 |
| Hydrogen Pa δ | 13,273.5 | +4.43 | −3.45 |
| He I | 14,304.9 | −0.32 | +1.73 |
| Hydrogen Pa γ | 14,447.3 | −0.21 | −0.50 |
| Hydrogen Pa β | 16,930.4 | +0.56 | +2.45 |

These are fitted emission amplitudes divided by formal pipeline errors. They are **not detection significances**. Local structure, contamination and correlated errors are not fully represented by the variance. Across sampled wavelength centers, the 95th percentile of this statistic is 2.73 in wide and 4.34 in deep. These are descriptive comparisons across overlapping windows and include real spectral features.

* **Pa δ** looks promising in the wide combined spectrum alone. The three individual ratios are −1.22, +4.30 and +0.14. Omitting pointing 13072 leaves a combined ratio of −0.76 for the other two. The deep product shows a dip at the predicted wavelength. This does not prove absorption or rule out weak emission.
* **[S III] 9533** is positive in both products. Similar or larger positive ratios occur at 8% of wide and 24% of deep comparison centers. Excluding pixels with extraction and calibration warnings drops the deep ratio to 1.04. Removing the strongest wide pointing leaves +0.33 in the individual-fit combination.
* No two emission features give convincing, repeated support. This remains true allowing each line to move by up to 40 Å. Searching offsets adds trials. The brighter redshift, 0.4240, was checked as a rival. A lack of infrared emission would not contradict the optical stellar absorption measurement.

The [combined fits](line_check.csv) and [per-pointing fits](dithers.csv) use local straight-line backgrounds and a Gaussian of fixed sigma 20 Å. We require at least three usable bins within 27 Å and at least five on each side more than 60 Å from the trial center, within the ±200 Å window. The base mask rejects NOT_USE, nonpositive variance, nonfinite flux or variance and zero contributing pointings. The secondary mask also rejects extraction problems, high/low and relative/absolute flux flags. Both retain LOW_SNR to avoid selecting positive flux. The [leave-one-out calculation](robustness.csv) combines individual amplitudes with inverse variance weights and removes the strongest positive amplitude/error ratio. This exploratory diagnostic differs from fitting the pipeline coadd. It is not an independent observation or a reconstruction of the mission stack.

## Which other spectra cover the position?

| Archive | Evidence and limits |
|---|---|
| Gemini GMOS-S | [Three masks](gemini.csv) appear in the wider search. [Mask definitions](slits.csv) for GS2012BQ059-15 and GS2017BQ048-01 leave at least 3.1″ and 132″ from the faint position even allowing arbitrary slit rotation, assuming nominal pointing. For GS2012BQ059-16 the definition file returned 404. Projecting the position through the S20131107S0099 acquisition WCS onto the S20131105S0201 mask flat gave approximately 33″ to the nearest slit in the central chip at [two](flat2500.csv) [thresholds](flat8000.csv). This is an approximate coverage check, not a precise registration. No evidence of a slit on 3648. |
| ESO | [Raw data](raw.csv) and [mode inventory](eso-specother.csv) turned up the same MUSE programme. The [other four blocks](../../../../spt-ne/perimeter/priority/overlap.csv) have no usable pixels at this position. Two EFOSC exposures from 68.A-0471(A) point 50–51″ away. Their headers give a 2″ slit and adapter angle −38.42°. The nominal cross-slit offsets are about 32–33″ at that angle. A GRIPS sky spectrum does not measure this pair. |
| MAST | [Completed cone searches](mast.csv) returned only images or light curves. Separate HST/JWST and Roman position filters returned zero entries within 5.4″. The earlier [Roman 1062 footprint test](../../../../deblend/segments/roman-nearest.csv) also missed the target. These are limits on indexed products only. |
| IRSA and ALMA | The [IRSA footprint search](irsa-point.csv) includes SPHEREx DR1. Its [cube metadata](spx.csv) give 6.44″ spatial resolution, more than eight times the separation. It cannot directly resolve this pair. The [ALMA footprint search](alma.csv) returned no matches within 5.04″. |

[Request log](queries.csv) records query URLs, status, failures and available checksums. Some CADC, MAST TAP and ESASky calls failed. No null result rests on a failed request. The search was not exhaustive across proprietary data, unpublished observations or unindexed surveys.

**Decisive next measurement.** Seek an independent optical spectrum that resolves the two positions and separates stellar absorption from gas emission. In particular, compare the Ca II H and K absorption pattern in the two stellar components. The faint proposed redshift puts the pair near 520 and 524 nm, while the brighter redshift puts it near 560 and 565 nm. This would test the redshift of the stars themselves, even if the gas extends across the field.

## Reproduce

Python 3.12 with NumPy, Astropy, requests and Matplotlib. Run in this directory. The offline commands use the supplied spectra, derived pointing measurements and fitted tables. The last command downloads approximately 212 MiB, verifies the two SHA-256 digests, checks observation and pointing lists and repeats the five table comparisons in a temporary directory.

```sh
sha256sum -c protocol.sha256
python infrared.py
python audit.py
python figure.py
python replay.py
```

[Source extraction](extract.py) uses the FITS metadata preceding each signal HDU. [Individual spectra](dither.py) are read directly from the same files. The signal and variance scales are 10⁻¹⁶ erg s⁻¹ cm⁻² Å⁻¹ and its square. The offset scan uses 2 Å steps and reports the maximum where interpolation of the Gaussian center permits a fit. NaN means an unavailable fit. Sky coordinates and identifiers are for this field only.
