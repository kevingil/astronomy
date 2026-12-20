# J0224 west • Two searches, one patch of gas

**Shelved in research** · [Measurements and decision](README.md) · [PDF](timeline.pdf) · [Timestamp ledger](timeline.csv)

On 17 December 2026, we searched public Webb observations for glowing gas away from the centers of galaxies and quasars. We saved a prediction west of the quasar J0224−4711. Less than four minutes later, a second Webb visit passed the test at that same spot. **11 hours and 56 minutes after that repeat result, the GA-NIFS team submitted a preprint describing the same patch as LE3.**

The coincidence is in the timing of the records. The [team’s dataset](https://doi.org/10.17909/9z3n-8k88) was registered on 5 November, six weeks earlier. Its description names J0224 and program 4528 but gives no position for LE3. We do not know when the authors first recognized it or how much time they spent on it.

## How long it took us

The first [archive response](../../../repeat-ifu/requests.csv) is our reproducible start. Our inventory script was saved about 14 seconds earlier. These are elapsed intervals, including other targets, downloads and pauses. They cannot tell us hours of labor, compute time or time previously spent building the search tools.

| 17 Dec 2026 UTC | Elapsed | What the original record shows |
|---|---:|---|
| 01:08:27 | Start | MAST returned 15,981 public Webb NIRSpec integral-field observation records. |
| 01:09:20 | 53 s | We selected [20 pairs of observations](../../../repeat-ifu/selected.csv) for the search. |
| 01:10:30 | 2 m 04 s | The first J0224 dataset, program 4691, was cached. |
| 01:12:04 | **3 m 37 s** | The [92 predictions](../../../repeat-ifu/trials.csv) included an oxygen signal at z ≈ 6.5211 west of J0224. We saved [checksums](../../../repeat-ifu/freeze.sha256) before testing the second visit. |
| 01:13:07 | 4 m 40 s | The J0224 science data from program 4528 were cached. |
| 01:15:37 | **7 m 10 s** | The [repeat test](../../../repeat-ifu/results.csv) passed at the original position and wavelength. |
| 01:17:01 | 8 m 34 s | [Separate line fits](../../../repeat-ifu/native.csv) measured oxygen and hydrogen in each visit. |
| 01:23:15 | **14 m 48 s** | [Measurements relative to the quasar](../../../repeat-ifu/gas.csv) placed the peak 1.702″ and 1.710″ west. |
| 01:26–01:33 | 18–25 min | We checked ALMA carbon emission and tested whether the quasar’s glare could mimic a stellar counterpart. |
| 02:12–02:16 | 64–68 min | We tested independent NIRCam spectra and compared the directions of velocity shifts in several lines. |
| 02:17:12 | **1 h 08 m 45 s** | We saved the [initial write-up](https://github.com/kevingil/astronomy/blob/0867153048053c1d88ce2a788b35955d306bde4b/research/repeat-ifu/README.md). |

## When the two records converged

| UTC | Event |
|---|---|
| 17 Dec · 13:11:39 | [Prieto-Jiménez et al., arXiv v1](https://arxiv.org/abs/2612.28618v1). This is the submission timestamp. Public announcement can occur later. |
| 17 Dec · 19:41:36 | Our [first repository commit containing the analysis](https://github.com/kevingil/astronomy/commit/0867153048053c1d88ce2a788b35955d306bde4b) followed the submission by 6 h 30 m. |
| 18 Dec · 06:12–06:14 | The follow-up search retrieved the preprint. Figure 10 places LE3 west of the quasar and Table D.1 gives a velocity consistent with both of our visits. |
| 18 Dec · 06:38:53 | We [committed the decision to shelve](https://github.com/kevingil/astronomy/commit/18b769a26da1b601e9409f0cf94c520e5bdd047b), about 26 minutes after the first retained follow-up response. |

The initial report and follow-up span about **29 h 30 m** from the first archive response to the decision, including the long gap between sessions. The recorded windows for the two sessions total roughly **95 minutes**. The first prediction predates the arXiv timestamp by 11 h 59 m 34 s. The second-visit result predates it by 11 h 56 m 01 s.

## Which data did what?

![Both Webb visits recover the oxygen peak west of the quasar](west.png)

**The decisive test used two JWST/NIRSpec G395H observations.** The data give a spectrum at each position. In [program 4691](../../../repeat-ifu/early.csv), observed 30 September–1 October 2024, we looked for two oxygen lines and a supporting hydrogen line. Then we checked the same sky position and predicted wavelengths in [program 4528](../../../repeat-ifu/late.csv), observed 11 October 2024. We did not shift the test to a brighter pixel. Only afterward did we measure the offset from the quasar in each image. The [preprint](https://arxiv.org/abs/2612.28618v1) uses 4528, so our additional observational evidence comes from 4691.

| Other evidence | What it contributed |
|---|---|
| [44 individual Webb detector files](dithers.csv), 22 exposures | All 21 usable exposures gave positive main oxygen flux and 19 exceeded three local noise estimates. These exposures make up the two visits. |
| [NIRCam images](continuum.csv) and [six ASPIRE grism exposures](../../../repeat-ifu/slitless/), program 2078 | The combined 2022 spectra favor oxygen, but one half of the data fell below the original threshold. Quasar glare complicates the images. |
| [ALMA](radio.csv) | No convincing carbon, carbon monoxide or millimeter continuum counterpart. |
| [Five VLT/MUSE cubes](lyman.csv), [four Gemini/GMOS spectra](gmos.csv) and [seven X-shooter slit spectra](trace.csv) | No repeatable, localized hydrogen counterpart. Only two X-shooter slit angles plausibly covered the position. |
| [Literature](priority.csv) and [catalogs](catalogs.csv) | The figure, projected offset and velocity identified LE3. General catalog searches alone had missed that association. |

**Why we shelved it.** We independently recovered real gas emission at a projected 9.5 kpc from the quasar. The paper reports 9.6 kpc. The observations still allow either a star-forming companion or gas illuminated by the quasar. We also found a [flux discrepancy](README.md#unresolved-flux-discrepancy) that remains unresolved. Neither the observation nor the timing establishes a new galaxy or discovery priority.

### How to read the clock

The [ledger](timeline.csv) distinguishes archive receipts, local modification times, Git committer dates and the arXiv submission. Clock times above omit fractional seconds, and elapsed intervals are rounded independently. The original analysis files used for timing were checked byte-for-byte against commit `0867153`. The saved arXiv response and DataCite record match the hashes in [the follow-up query log](other.csv) and [original DOI log](../../../repeat-ifu/doi.csv). Local file times are useful for reconstructing our work but are mutable. Git commits alone do not establish public release times.
