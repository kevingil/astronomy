[← Astro](../../README.md)

# J0454 SW · A candidate emitter behind a known quasar

**Ready for submission as a candidate · 16 December 2026 · Not yet submitted**

The bright quasar VDES J0454−4448 lies at redshift 6.0581. In archival JWST spectra, a compact patch of light appears 1.78″ southwest of it at three wavelengths. The two oxygen lines and Hα agree on a higher redshift of **about 6.333**. Their light has traveled for about **12.92 billion years**. We have a good measure of when the gas emitted this light. The age, size and nature of its host remain unknown.

[SkyDex page draft](skydex/findings/jwst-j0454-sw.md) · [Reproduction files](skydex/findings/code/jwst-j0454-sw/) · [Review checklist](REVIEW.md) · [Research register](../../research/README.md)

![Sky comparison and spectra at the southwest position](skydex/findings/assets/jwst-j0454-sw/sky.png)

The gold ring marks the same position in two views of the NIRSpec field. The left view averages the continuum using a median. The right isolates [O III] 5008 after subtracting the surrounding continuum. The cyan marks locate the quasar. Gray areas have missing data. Each spectrum below tests one predicted wavelength. The dashed markers show the expected centers at the median oxygen redshift. The maps use different nonlinear stretches.

## Position and measurements

| Quantity | Result |
|---|---|
| Fitted oxygen peak in the JWST cube, ICRS | 73.507276°, −44.809120° |
| Offset from the fitted quasar | 0.583″ west, 1.682″ south |
| Position tied to the Euclid quasar | 73.507235°, −44.809093° |
| Registration allowance | At least 0.1–0.2″ |
| [O III] 5008 across four placements | z = 6.33285–6.33321, median 6.33306 |
| Age of the universe at emission | About 867 million years |
| Comoving radial distance | 8.56 Gpc |
| Angular scale at emission | 5.66 proper kpc per arcsecond |

The distances assume Planck18 and the measured gas redshift. The angular separation cannot give a physical distance between the two objects at different redshifts. The evidence does not establish gravitational lensing, a pulsar, an active nucleus or a resolved galaxy. A compact star-forming region is one possibility.

## How the source was selected

[GO 5645](https://www.stsci.edu/jwst-program-info/program/?program=5645), observation 097, used NIRSpec G395H/F290LP for 5,252 seconds on 28 December 2024. The original search of the [MAST cube](https://mast.stsci.edu/api/v0.1/Download/file?uri=mast%3AJWST%2Fproduct%2Fjw05645-o097_t097_nirspec_g395h-f290lp_s3d.fits) looked for oxygen doublets outside the quasar core. The [signed search](skydex/findings/code/jwst-j0454-sw/counts.csv) found 380 positive and 234 negative primary peaks. Eleven positive and ten negative pairs passed. No pair passed the additional Hβ threshold.

We followed the highest combined positive oxygen and Hβ score because Hα was also visible on the second detector. Its Hβ score was 1.97 against a cut of 2. This was an exploratory decision. Hα contributed to selection. In a [post-selection test](data/shifted.csv), four of 2,000 shifted line patterns scored as highly somewhere in the field. The experiment does not measure the survey-wide false-positive probability.

## Final candidate check

[Verification record](REVIEW.md) · The compact gas emission merits a candidate report. After fitting the quasar continuum, each oxygen line and Hα exceeds every usable comparison aperture at the same radius. The test reuses the same visit and does not establish an independent discovery. See the [control measurements](skydex/findings/code/jwst-j0454-sw/glare.csv).

## What repeats and what fails

![Individual profiles from the better-covered placements and their mean](images/interior.png)

The stronger oxygen line appears in all four placements. Only 1 and 3 have complete coverage near all four lines. Those two recover both oxygen components and weaker Hα at consistent wavelengths. Hβ remains tentative. All four exposures contributed to the same visit.

![Detector residuals and fractions of eligible samples](images/detector.png)

At the detector level we excluded every nonzero quality flag and estimated each row’s background from nearby wavelengths. The two interior placements retained 53/56 and 44/48 samples for the strong oxygen line, 50/61 and 61/65 for the weaker oxygen line, and 77/81 and 82/84 for Hα. Even after omitting each contributing instrument slice in turn, the mean stays positive for each of those transitions in both placements. Placement 4 retains 21/70 Hα samples and fails the slice test. These are detector samples, not independent photon counts.

**The oxygen ratio depends on the fit.** The 0.16″ aperture gives 3.01. A weighted spatial fit gives 2.23. The [per-placement test](skydex/findings/code/jwst-j0454-sw/doublet.csv) also shows dependence on the fitted wavelength range. Agreement with the theoretical ratio near 2.98 cannot serve as independent confirmation. The relative line positions offer stronger evidence.

## Other telescopes and prior work

![Euclid VIS and NISP images with the JWST offset in cyan](images/euclid.png)

The cyan rings mark the registered position. Euclid DR1 tile 102024510 shows no convincing counterpart. The combined Y, J and H fitted core excess is −33 nJy against a local scatter of 30 nJy. Our [injection test](data/injected.csv) recovered 477 of 500 compact 200 nJy sources, falling to 110 of 500 after adding 0.5″ of broadening. A faint or diffuse host could escape detection. The previous [ESO MUSE analysis](data/lya-inputs.csv) found inconclusive Lyα. The [ALMA frequency windows](data/alma.csv) miss the expected carbon line at 259.18 GHz.

The quasar has been known since [Reed et al.](https://arxiv.org/abs/1504.03264). Its carbon-line redshift comes from [Decarli et al.](https://arxiv.org/pdf/1801.02641#page=22). The [same-day catalog and literature review](REVIEW.md) found no separate identification of the southwest emitter. The [VizieR rows](data/recentered.csv) near it describe telescope pointings and a constellation lookup. The [22-paper screen](data/papers.csv) included five Aether papers.

The follow-up search covered 2,168 Markdown files at [SkyDex revision 503df90](https://github.com/macrogrants/skydex/tree/503df9052d10fd1432e9016bd940b2658267b17b/findings), 1,952 issue and PR records, and 1,811 comments. No tested text pattern identified J0454 SW. Catalog incompleteness, unindexed figures, aliases, bulk files and unpublished work remain limitations. Discovery priority is open.

## What would change the interpretation?

A new spectrum at a different orientation, with the source well inside the instrument footprint, could confirm the redshift and test the oxygen ratio. Deep continuum imaging could reveal a separate stellar host. An earlier public identification at the registered position and redshift would change the novelty assessment.

## Reproduce the JWST analysis

From this investigation folder, with Python 3.12 in a clean environment, run the following commands.

```sh
cd skydex
python3 -m pip install -r findings/code/jwst-j0454-sw/requirements.txt
python3 findings/code/jwst-j0454-sw/verify.py --tables
python3 findings/code/jwst-j0454-sw/verify.py --out J0454-output
```

The first test checks the bundled tables offline. The second downloads the combined cube and eight detector-placement cubes by HTTP range, compares checksums and rebuilds the measurements and plots. For the detector test install the companion detector-requirements.txt and run verify.py with --detector using a new output directory. The [manifest](SHA256SUMS) covers the precise candidate package. The surrounding archive tables are supporting context and are outside the JWST replay.

Public JWST archival observations from MAST, NASA, ESA, CSA and the Aether survey team. Supporting data from Euclid, ESO and ALMA. Analysis by Kevin (@kevingil) with OpenAI Codex.
