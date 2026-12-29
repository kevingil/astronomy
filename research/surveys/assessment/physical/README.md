# SPT J0411 and ACT J0414 | Final physical review

18 December 2026 UTC · **Shelve both SkyDex drafts.** The [gas measurements](../muse-review/) remain useful. The data do not yet identify a repeated galaxy image at SPT or a separate galaxy at ACT. The [subsequent J0224 review](../west/) also shelves the western peak. The earlier published [SPT northeast entry](https://skydex.org/spt0411-euclid-pair) is a different system.

## SPT J0411 · Does the foreground galaxy show the same source twice?

Two regions on opposite sides of the foreground galaxy show [O II] at nearly the same redshift (0.921886 and 0.921936). The fixed spectroscopy apertures are 6.53″ apart. Their map maxima are 6.37″ apart. The cluster and an apparent lensed spiral near B were already known ([Euclid Q1, Fig. 8b](https://arxiv.org/pdf/2503.15330v1#page=10)). The question is whether A repeats a particular feature of B.

![Oxygen map and predicted images](spt.png)

### What the lens predicts

We used five [mass fits](../../ab/decision/mg.csv) constrained by magnesium absorption in the z ≈ 1.771 outer arc. These use other wavelengths from the same exposures. No inner oxygen constraint entered the mass fits. We mapped B's light back to the source plane, then projected it toward A. The early map uses October 21–22 and the later map October 24–25. All four nights had previously been inspected. These are exploratory comparisons.

| Central scale | Predicted B peak relative to A | Oxygen map correlation | Median from two-flow control | Controls matching or exceeding data |
|---|---:|---:|---:|---:|
| 1.00″ | No root on A side | 0.545 | 0.549 | 52/100 |
| 1.55″ | No root on A side | 0.895 | 0.901 | 67/100 |
| 1.75″ | 0.815″ away | 0.907 | 0.910 | 60/100 |
| 2.05″ | 0.507″ away | 0.900 | 0.896 | 37/100 |
| 2.35″ | 0.640″ away | 0.738 | 0.740 | 54/100 |

[Root solutions](transfer.csv) · [Source reconstruction and optical checks](reconstruction.csv) · [Noise simulations](mock.csv)

The strongest image resemblance also arises in simulations where the foreground lens does not repeat the gas. We sampled line-free channels as entire spatial maps and matched the outer-field scatter. Simulations use the previously fitted two-flow alternative and each fixed lens solution, 100 draws per model per scale. The smooth lens simulations were more alike than the actual images in all five cases. These results challenge those particular models. The alternative was fitted on this field, noise correlations are approximate, and unmodeled structure or magnification can reduce similarity. The counts are **not odds of lensing**.

Correlations are Spearman ranks over each model’s own footprint, with a 0.025″ source-plane interpolation kernel and a 0.04″ support cutoff. They cannot rank the mass models directly. Independent Euclid VIS and H images after radial foreground subtraction show some matching structure at 1.75″ (ρ = 0.38, 0.46), weaker or unstable elsewhere. The residual light may include foreground structure. A model with no opposite-side solution for B's peak can still map part of B's surroundings across the lens.

### Can the other measurements break the tie?

* **Motion and line ratios.** We fitted both oxygen lines in nine spatial samples around B, tracing the predicted images into the later data. For a unique reversed image we compared velocity within 30 km/s and red-to-blue amplitude ratio within 0.20, requiring both lines above five local scatter units. At 1.75″, three of four samples matched. [Eight of 23 rotated patterns](rotation.csv) did as well. At 2.05″, two of four matched and 16 of 23 rotations did as well. The rotation angles are correlated. No tested orientation uniquely matched.
* **Instrument response.** The [6300 Å sky variance profiles](resolution.csv) differ by at most 8% in width between A and B. Scaling the nominal instrumental width by those local ratios and subtracting its variance leaves B broader on all nights. With an approximate linear velocity gradient and seeing correction the ordering still holds ([sensitivity calculation](broadening.csv)). The nearer 7144 Å feature hit fit bounds. The sky variance is only a proxy and these products lack a directly measured local line response at 7164 Å. Intrinsic dispersions remain uncertain. A lens can weight different gas velocities unequally.
* **Chance alignment.** In [VizieR MUSE samples](fields.csv), among high-confidence sources at 0.4 < z < 1.45 separated by 2–7″, 3/834 UDF DR2 pairs and 1/322 MUSE-Wide oxygen pairs matched within 10 km/s. At 30 km/s those counts rose to 11 and 7, versus mean counts of 2.13 and 0.67 in 5,000 redshift shuffles. [Full counts](frequency.csv) include the overlapping UDF DR1 release. Similar redshifts are uncommon but clustering matters. The shuffles remove clustering. The observed ~8 km/s difference is below one MUSE channel. Whole field galaxies differ from gas knots in a selected lens. No reliable chance probability for this specific geometry follows.
* **Independent spectra.** [Gemini archive](gmos.csv) returned four science exposures and six calibrations. [Mask 15](slits.csv) crosses A and misses B. Mask 16 and the individual CDS spectrum were unavailable. The [night-sky wavelength check](slit_range.csv) gives red edges near 6760–6940 Å around the expected detector rows, short of [O II]. Mask 16 rows are approximate. The [other MUSE pointing](../muse-review/extra/north.csv) missed both apertures.

**Reopen SPT** if independently constrained mass models predict multiple resolved features in A with the right mirrored positions, velocities and line ratios, and outperform an alternative with distinct gas flows. The present evidence also allows one extended or disturbed galaxy. No new double-source-plane lens claim.

## ACT J0414 · Which stars belong to the oxygen source?

The [O III] doublet at z ≈ 0.71085 places emitting gas behind nearby galaxies at z ≈ 0.190. A star-forming knot, a separate faint galaxy and magnification of an extended source remain possible.

![Euclid residuals at ACT](act.png)

* **Position.** We fitted the neighboring galaxies with six Gaussian scales per center, using two angular models and masking the inner 1.05″ around the gas. Within 0.85″ of the gas, the [strongest compact residual](photometry.csv) was 0.61″ away in Euclid VIS, Y, J and H under both models. The peak moved with smoothing. Diffuse light crosses the gas position. The continuum and gas apertures overlap at MUSE resolution. The 0.61″ difference alone cannot establish separate objects.
* **Colors and spectra.** We approximately matched resolution at 0.5″ (Euclid) and 1.4″ (Euclid and Legacy DR10 griz). Six [EAZY templates and SVO filter curves](templates.csv) fit the [residual colors](colors.csv) at the foreground and gas redshifts comparably well. At 1.4″ the weighted residual sums differ by less than 0.3 for both positions and both subtraction models ([scan](sed.csv)). Sparse bands, blending, correlated data and assumed Gaussian image widths preclude a reliable photometric redshift. In five new MUSE windows covering 6470–7090 Å the [4000 Å break and calcium H/K checks](stellar.csv) gave no repeatable stellar identification at the gas redshift. Continuum estimates depend on the background annulus and the atmospheric B band affects the red window.
* **Recovery.** We injected Gaussian sources into the images and refitted the foreground ([864 trials](recovery.csv)). For a point source in VIS at five local scatter units, approximately 0.019 µJy, 35/36 passed. For a 0.45″ source at five units, approximately 0.22 µJy, 31/36 passed. Recovery requires a forced measurement above three local scatter units, within 50% of input, with a baseline below three. [Fixed-background tests](injections.csv) use 250 comparison sites per setting. Euclid flags, correlated sites, foreground modeling, and assumed sizes limit these diagnostics. They do not give a universal luminosity bound.
* **Another image.** We scanned circular isothermal lenses centered on the 6dF and 2dF positions over 300–800 km/s. Of [74 conditional predictions](act_geometry.csv), 60 have five usable products and 14 have four. All have both nights. [Neither line repeated](act_images.csv) at those positions above three local scatter units on both nights. Adding a compact copy scaled by each model’s flux ratio to the local responses would clear that threshold for the stronger line in 61 cases and [both lines in 34](act_limits.csv). The result disfavors bright compact copies in this family. These positions overlap and the grid is not a measured cluster mass distribution. Faint or extended images remain possible.

**Reopen ACT** when a resolved stellar spectrum links a component to z ≈ 0.71085, a velocity map connects the gas to a host, or an independent mass model predicts a verifiable counterpart.

## Reproduction

Run `python research/assessment/physical/verify.py` for the retained results. For full remeasurement use the astronomy checkout, Python 3.12 and the [pinned MUSE dependencies](../../../spt0411-inner/skydex/findings/code/muse-spt0411-inner/requirements.txt). Run `bash research/assessment/physical/replay.sh fetch` from the repository root on a scratch checkout. This downloads public data, refreshes receipts and rewrites analysis products. Run without `fetch` to reuse the cache. The [earlier review](../muse-review/) covers original science-array verification. The new [SPT sky](sky.csv), [ACT continuum](continuum.csv), [Euclid ACT](image_receipts.csv), [Euclid SPT](../../ab/catalog/sw-ranges.csv) and [Gemini](spectrograph.csv) receipts identify the additional data. A changed service response can require review before replay.

Based on ESO programme 116.28YT.001, Gemini South GS-2012B-Q-29 and GS-2012B-Q-59, ESA Euclid, Legacy Surveys, IRSA, CDS VizieR, MUSE-Wide and MUSE HUDF. Analysis assisted by OpenAI Codex.
