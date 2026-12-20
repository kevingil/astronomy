# Two candidate measurements from VLT/MUSE

> **Superseded.** The [physical review](../physical/) shelves both reports. Preserve the measurement checks below as research.

18 December 2026 UTC · Review before submission · ESO programme 116.28YT.001

J0224 west remains on the shortlist by request. Both reports below are prepared separately on the SkyDex fork. The older drafts stay retired. Neither report claims discovery priority.

## 2. ACT J0414, knot 200

[Read the candidate report](https://github.com/kevingil/skydex/blob/c6108eeb1a8417b48cc2cc0fa7e382ca4c171bb3/findings/muse-act0414-200.md) · [Spatial controls](data/localize.csv) · [Archive replay](checks/act-final.txt)

The two oxygen lines place the emitting gas at **z ≈ 0.71085**, behind foreground galaxies at z ≈ 0.190. The stronger line is more prominent at the knot than at all 12 surrounding positions in five of five products. The weaker line passes in four of five. This compares contrast against local spectral scatter. The five products share four observing blocks and two nights. The comparison is exploratory.

The two sampled paths show no bright continuous bridge at the tested wavelength. Sparse sampling can miss curved or velocity-shifted gas. **Shelve the separate-galaxy claim.** Reopen it with resolved starlight at the gas redshift or a deeper velocity map connecting the knot to a host.

## 3. SPT J0411, inner regions A and B

[Read the candidate report](https://github.com/kevingil/skydex/blob/cc30f3a90e63fc05f9d58d3f272484337246d070/findings/muse-spt0411-inner.md) · [Width comparisons](data/profiles.csv) · [Aperture checks](data/apertures.csv) · [Archive replay](checks/spt-replay.txt)

Two gas peaks 6.53″ apart have nearly the same redshift (0.921886 and 0.921936). The northwest lines are broader on all four nights. Using widths from the other region made the later spectra fit 2.76–4.14 times worse by RMS residual in 0.7″ apertures. All 24 comparisons favored the original ordering, including the reverse split. The 80 fits varying position and background subtraction preserve that ordering. These checks reuse the same observations. They do not resolve the instrumental contribution or intrinsic gas motions.

**Shelve the lens interpretation.** [Model residuals](checks/spt-lens.txt) are 1.625 for the outer-arc-constrained model and 1.633 for two flows. An alternative joint fit uses the inner data and cannot independently establish lensing. Reopen with resolved velocity maps and independent predictions for corresponding features. The known lens, spiral and outer arc have prior identifications. The [published northeast finding](https://skydex.org/spt0411-euclid-pair) is 43.5″ from A, at different redshifts and in different exposures.

## Data and limits

- We checked science-array hashes and repeated extractions for 25 ACT and 20 SPT cutouts from eight exposures per field. The map calculations warn about missing pixels. All samples in the extracted oxygen spectra are finite. The SPT hydrogen spectra contain 16 missing samples near the red edge. The width comparison uses oxygen alone.
- [Queries](sources/requests.tsv) cover SIMBAD via IDIA, NED and Euclid DR1 wide and deep catalogs within 10.8″ of each position, with spectroscopic candidates for the returned Euclid object IDs. We found no independent assignment securing either interpretation. [VizieR Gaia DR3](extra/gaia-log.csv) places the nearest entries 3.345″, 20.838″ and 24.491″ from ACT, A and B respectively.
- [Other searches](extra/logs.csv) include Legacy Surveys via VizieR, INSPIRE and MAST. A 7.2″ HST, JWST and Roman query around each field center returned no records. ESO processed coverage queries failed. We checked [raw inventories](extra/raw-log.csv) and tested the [neighboring MUSE pointing](extra/north.csv). None of its four cutouts covered either SPT aperture at the doublet. Coverage and literature searches are incomplete.
- SkyDex [ACT](checks/act-check.txt) and [SPT](checks/spt-check.txt) checkers and both PR policy checks passed locally against upstream revision 28ba47b0. Intermittent SIMBAD and Gaia errors are recorded. Direct SIMBAD and Gaia DR3 results are retained. Some specialized Gaia checks remain unavailable. We checked open and closed PRs for J0411, J0414 and the two approximate redshifts. A missing catalog match cannot establish priority.

Run `python3 verify.py` from this directory to check the saved catalog hashes and reproduce the comparisons. Each linked report includes the code, dependencies and data receipts for its full replay. The raw science cubes and literature payloads are excluded.
