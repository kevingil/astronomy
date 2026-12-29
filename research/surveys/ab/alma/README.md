# Track A · ALMA in two UDS fields

**Hold.** We recovered a known galaxy, AS2UDS0116.0, at 34.333457°, −5.218260°. Three observations agree on the frequency and direction of a velocity gradient. A possible eastern companion failed the independent check. No new source passed the [selection rules](protocol.md).

## Search and controls

| Test | Strongest positive | Strongest negative | Decision |
|---|---:|---:|---|
| [Blind spectral patches](cubes-peaks.csv) | 5.33 | −5.23 | No peak reached 6 |
| [Blind 3 mm images](broad.csv) | 7.15 | −4.86 | One known source at both filter widths |
| [Targeted CO searches](priors-peaks.csv) | 4.53 | −4.72 | None passed |
| [Cubes at the image peak](candidate-peaks.csv) | 16.29 | −5.03 | One broad line, spatially resolved |

Scores use local scatter estimated from the median absolute deviation times 1.4826. They do not account for the number of trials. The four spectral windows share each field’s observing time. Positive and negative peaks use identical masks and filters. Peak tables retain extrema for each filter and peaks above 4.5 before merging, so weaker rows are incomplete.

The [ALMA observations](alma.csv) cover both fields in four windows each. We searched **two 1.3″-radius patches** in the spectral cubes, or about 10.6 square arcseconds total. Only the four-window images cover the full 2–23″ annuli. Three channels in UDS28473 window 25 failed the scatter cut. We excluded spectral edges and any filter touching a flagged channel. [Control counts](cubes-controls.csv) list positive and negative magnitudes before merging. Six additional [known positions](../webb/predictions.csv) had in-band CO predictions. For these we searched within 0.30″ and ±500 km/s of each applicable prior, including alternate redshifts.

[Injected sources](injections.csv) crossed the 6 threshold in 22 of 24 trials at nominal strength 8 and 2 of 24 at strength 4. These paired tests span three spectral widths and three radial offsets. They add an approximate beam-shaped source after median subtraction to test filtering and peak recovery within one beam and one spectral sigma. They cannot measure completeness of calibration, imaging or baseline subtraction.

## What the positive control shows

The off-axis peak at 15.41″ from UDS16442 scored 4.40 and 6.12 in the two frequency halves. Its weakest leave-one-window-out score was 5.09. [Primary-beam gains](gains.csv) were 0.81–0.86 at the peak. The original spectral cube and four-window images reuse visibilities, so we also checked [two separate observations](repeat-obs.csv) with disjoint observing dates.

![Channel maps of AS2UDS0116.0 showing an east-to-west shift across the line, with a broad aperture spectrum](control.png)

The white contours mark 4, 8 and 12 local scatters after smoothing. The ellipse shows the native restoring beam. [Channel maps](control.csv) and the [aperture spectrum](spectrum.csv) show a continuous feature. In the [independent comparisons](comparison.csv), the emission centroid moves west by 0.264″, 0.162″ and 0.267″ between 107.21–107.27 and 107.33–107.39 GHz. This is consistent with ordered motion. It cannot establish a dynamical model.

The 0.4″ aperture yields mean frequencies of 107.3045, 107.3082 and 107.3039 GHz over 107.21–107.39 GHz. CO(3–2) at 345.79599 GHz implies **z ≈ 2.2225**, consistent with [KAOSS Hα at z = 2.223](https://arxiv.org/abs/2612.08205) for AS2UDS0116.0. A nearby catalog redshift of 2.3855 would put CO outside the observed band. The galaxy itself was a CONDOR target under the alias UDS17159. The measured flux integrals differ by a factor of about 2.5 across images with different beams, apertures relative to those beams and imaging residuals. Use them only as diagnostics. A common visibility reduction would be needed for physical fluxes.

A secondary peak 0.60″ east-southeast at 107.2295 GHz scored 6.17 in the original search. At the fixed position, frequency and width, the separate comparison filter gave 7.30 in the selection data and only 2.11 and −0.02 in the other observations. No distinct galaxy or new clump is established. See the [Webb comparison](../webb/comparison.png) and [literature checks](../prior/pdfs.csv).

## Reproduce

From this folder, use Python 3 with NumPy, SciPy, Astropy, Matplotlib and Requests. Run `python verify.py` for the offline summary checks. To regenerate tables, run the following in a clean checkout. The data downloads use about 1.5 GB under the repository's ignored `xrayhunt_runs/ab/alma/` directory.

```sh
set -e
for step in discover links mfs cubes broad primary follow lines recovery control repeat compare
do
    python "$step.py"
done
python verify.py --cache
```

The [MFS](mfs.csv), [primary beam](primary.csv), [blind](cubes.csv), [follow-up](candidate.csv), [prior](priors.csv) and [repeat](repeat.csv) receipts include archive URLs and SHA-256 digests. SODA FITS headers may vary. Compare the pixel digests in the data_sha column with the committed copies before accepting a rerun.

This research used ALMA data ADS/JAO.ALMA#2024.1.00100.L and ADS/JAO.ALMA#2021.1.01291.S. ALMA is a partnership of ESO (representing its member states), NSF (USA) and NINS (Japan), together with NRC (Canada), NSTC and ASIAA (Taiwan), and KASI (Republic of Korea), in cooperation with the Republic of Chile. The Joint ALMA Observatory is operated by ESO, AUI/NRAO and NAOJ.
