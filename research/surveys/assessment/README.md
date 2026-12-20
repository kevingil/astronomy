# Scientific review of the 15 retired SkyDex drafts

> [18 December physical tests](physical/) supersede the [candidate measurement review](muse-review/). Shelve ACT 200 and the SPT inner pair. [J0224 west](west/) matches the reported emitter LE3 and is also shelved. The historical decisions below date to 17 December.

17 December 2026 UTC · [Active queue](../../../findings/queue.csv) · [All 54 positions](../review/ledger.csv) · [New catalog requests](lookups.csv)

One measurement is prepared for review. The other 53 positions stay in research. No new submissions were made. The older Chandra result [already merged as #1825](https://github.com/macrogrants/skydex/pull/1825) is outside this decision.

[Previous branch heads](retired.csv) identify the retired fork commits. [Research copies](packages.csv) preserve the original astronomy drafts, which can differ from later fork edits. [Previous screen](previous-screen.csv) records the original recommendations. Treat all old report pages and historical validation records as evidence only. Do not submit those drafts.

## Decisions and conditions for revisiting

| Earlier investigation | Decision | What could change it |
|---|---|---|
| [SPT northeast gas](../../archive/spt-gas/) | Replace only the 242 analysis with the [optical pair comparison](../../../findings/spt0411-pair/). Keep 226 and 84 here. | Test the velocity field at 226 with independent data. Establish what the 84 redshift adds to earlier spectroscopy. |
| [SPT inner pair](../../spt0411-inner/) | Hold. Both gas measurements survive. The lens and two-region models predict nearly equally well. | Predict position, parity and resolved velocity structure without fitting the pair itself. |
| [J0224 west](../../archive/j0224-gas/) | Shelve. The [deep review](west/) identifies this as LE3. | Resolve a stellar host or distinct kinematics in another line. |
| [SPT plume](../../archive/spt-plume/) | Hold. A velocity trend alone does not identify the cause. | Model rotation and nearby emission with uncertainties and an independently chosen direction. |
| [SPT arc](../../archive/spt-arc/) | Hold. Aperture moved after inspection. | Secure another transition at a fixed position in separate spectra. |
| [ACT 200](../../act0414-200/) | Hold. The gas measurement survives. | Compare component spectroscopy and test spatial continuity with nearby gas. |
| [J0454 SW](../../j0454-sw/) | Hold. One visit with incomplete detector coverage. | Repeat Hα and oxygen at a second orientation. |
| [Carousel](../../archive/carousel-gas/) | Hold. The older Hβ tests fail. | Resolve the stellar velocity near member 2667 and test contamination of the arc. |
| [Chandra survey](../../archive/chandra-survey/) and [pilot](../../archive/chandra-pilot/) | Hold both searches. Event excesses survive. | Model exposure and the point spread function, estimate flux errors and compare current catalogs before considering one combined study. Preserve separate selection functions. |
| [SPT single lines](../../archive/spt-lines/) | Shelve. Recurrence poorly distinguishes the signs. | Obtain another transition in independent data. Count 225 and 379 once. |
| [ACT wide](../../archive/act-wide/) | Shelve. The doublet is conditional and trial 4 depends on subtraction. | Confirm a second line at the predicted wavelength. |
| [J0148 offset](../../archive/j0148-offset/) | Shelve. Recentring reused selection data. | Test Hα in independent spatially resolved spectra. |
| [Registered lines](../../archive/registered-lines/) | Shelve. Five recoveries depend on realignment. | Validate on unseen targets and establish line identities. |
| [ESO 399-20](../../archive/eso399-gas/) | Shelve. The host disk has comparable velocities. | Show a residual beyond a resolved model of the rotating disk. |

## What changed

Run `python research/assessment/recheck.py` at the repository root to recompute the following comparisons from retained tables. These are exploratory checks on existing data.

* **Inner pair.** Fitted B minus A velocities range from −1.73 to +17.77 km/s across four nights. Omitting each night in turn gives means from +4.51 to +11.01 km/s. Fitted widths are 1.04–1.08 Å at A and 1.64–1.78 Å at B. This needs a spatial model accounting for resolution and aperture differences. The measurements neither establish nor rule out multiple imaging.
* **J0224.** Hα offsets from the stronger oxygen line are −23 and +11 km/s in the two visits. The later Hβ offset is +67 km/s at peak divided by local scatter of only 2.61. The [original trial](../../repeat-ifu/results.csv) passed both visits. The later Hβ measurement is weak confirmation. The [ancillary observations](../../repeat-ifu/) remain inconclusive.
* **226 correction.** The archived draft labels 4.95 versus 31.21 and 7.03 versus 22.30 as full-interval losses. Those are the 0.6–2.0″ gap scores. The full scores are 9.61 versus 40.35 and 7.75 versus 24.76. The [more flexible comparison](../../spt-ne/kinematics/) allowing a gradient gives mixed results.
* **Single lines.** Positive repeats number 183/211 and negative repeats 207/242. The 1.2 percentage point difference is a diagnostic for this selection procedure, not a false discovery rate.

## The one measurement retained

The [new analysis](../../../findings/spt0411-pair/skydex/findings/code/spt0411-euclid-pair/) tests two published optical positions separately in each of four blocks. It uses the same eight exposures as the earlier northeast search. The full ESO replay matched all 16 cutouts and the derived measurements and controls. Five gas features favor source 3648 in each block, including a registration sensitivity test. Across two positions and 20 maps with either sideband sign, all 80 artificial placements preferred the injected position. The tests share data and cover only the measured strengths.

The finding is useful for assigning gas in a blend. The previous optical detections, extraction flags, shared calibration, fixed registration inputs, alternative physical hosts and incomplete publication search limit the claim. No member of the cohort is established as a new object with confirmed form and distance.

## Prior work and access limits

The [request log](lookups.csv) records URLs, response hashes and failures. VizieR broad requests returned HTTP 404. The Harvard mirror returned [SPT-GMOS](https://arxiv.org/abs/1609.05211) at 6.833″ from the fitted 242 position (6.805″ from the catalog center) with z = 0.433097 and at 1.602″ from A with z = 0.419479. The nearest Legacy DR8 photometric entry in VII/292 is 1.698″ from J0224 west. It cannot identify that component. See [earlier catalog checks](../skydex/catalogs.csv) and [Euclid frame matches](../../spt-ne/perimeter/priority/field/epochs/).

ESO telbib gave no results for 116.28YT. The SuperBIT DOI page still describes future data. INSPIRE returned zero records for the two narrow SPT queries and seven for the J0224 query, including [Q-IFU](https://arxiv.org/abs/2511.06085) and [ASPIRE](https://arxiv.org/abs/2602.04979). These limited searches cannot exclude unindexed work or source lists. SkyDex PR searches for 0411-4819, 62.8031, 116.28YT and J0224-4711 returned no matches. Refresh before filing.

At the exact catalog position, the SkyDex checker found the nearby NED matches but its SIMBAD and Gaia checks were unavailable. The IDIA SIMBAD mirror returned the same SPT-GMOS entry. ESA Gaia returned 503. An HTTP 200 VizieR response contained a database error. A retry on the Harvard mirror with the repository's schema validator returned zero Gaia DR3 sources within 10″. The empty result applies only to that stellar catalog. The broad extragalactic search remains incomplete.
