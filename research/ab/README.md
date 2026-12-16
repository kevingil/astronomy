# Tracks A and B · 16 December 2026

[← Research](../) · [Original field choices](../next/) · [Register](../REGISTER.md)

| Track | What we checked | Outcome |
|---|---|---|
| A · [ALMA](alma/) and [Webb](webb/) | Two CONDOR fields. Continuum over two annuli, spectral searches in small patches, catalog predictions and independent observations. | Recovered AS2UDS0116.0. The eastern peak failed two independent tests. |
| B · [VLT/MUSE](muse/) | Two SPT pointings and one ACT pointing. Held-out nights, negative extrema and spectra at the original positions. | [ACT emission knot](../../findings/act0414-200/) and [SPT gas redshift pair](../../findings/spt0411-inner/) prepared separately. |
| B · [Source checks](catalog/) and [lens modeling](model/) | Euclid, Legacy, literature, redshift tables and counterimage predictions. | Spectral evidence is stronger than the lens interpretations. Both cluster lenses have prior publications. |
| B · [SPT J0411 reconstructions](inversion/) | Separate gas maps, eight lens fits and later-night spectral tests. | Partial repetition is plausible. Two velocity fields explain the data about as well. The number of galaxies remains open. |
| B · [SPT submission decision](decision/) | Stellar absorption, outer arc maps and later-night spectral checks. | Ready for paired redshift review. Hold the image identification. |

## What to try next

1. Resolve the ACT knot and check the [fainter 8000 Å doublet](catalog/ACT.md) against deeper spectroscopy. Neither proximity to a lens nor a matching position alone establishes a second image.
2. For SPT, use higher-resolution imaging to test the predicted orientation and positions of multiple knots. The outer magnesium arc alone permits different image counts.
3. Revisit [northeast knots and extended gas](muse/). Require independent evidence for discrete objects before promoting a satellite or gas-stripping claim.
4. Extend the ALMA search in small spatial tiles. Only 10.6 square arcseconds have been searched blindly at individual frequencies. Preserve line-free injections, inverted controls and primary-beam masks.

## Priority and reproducibility

The [SkyDex inventory](prior/skydex.csv) records Markdown file paths, hashes and potential keyword matches at the [pinned revision](prior/revision.txt). Reviewed matches included unrelated date fragments and coordinate substrings. The actual per-object check also uses SkyDex's positional duplicate checker. In a scratch copy, run `python skydex.py "$(cat revision.txt)" CACHE` from `prior/` with GitHub CLI available. The cache holds downloaded Markdown. [Full-text results](prior/papers.csv), [queries](prior/searches.csv) and [paper checks](prior/pdfs.csv) supplement the survey-specific reports. Search results can change and omit relevant papers.

Each [finding](../../findings/) contains an offline spectrum check and an optional full re-extraction from ESO. The broader search scripts and signed trials stay here. Use the individual reports for commands, coverage gaps and selection changes.

### Live review on 16 December

The [original checker report](prior/checker.md) found no internal duplicates in the pinned checkout with both drafts loaded. The revised SPT package uses the [newer checker report](decision/checker.md) with a refreshed ledger. Both validated the images and reproduction blocks. A match flag means a neighbor warrants review.

- For SPT, SIMBAD's J041110.98−481939.3 at 1.6″ marks the central lens. The previously reported A.1 arc and the cluster record are also nearby. Foreground light overlaps region A. The [registered comparison](catalog/) distinguishes the published outer arc and the previously flagged spiral.
- For ACT, the nearest SIMBAD galaxy in the checker is 6.8″ away. Gaia DR3 4837301788653297152, at 3.3″, is close to the bright western light. Its position is outside the 0.7″ aperture. The western [control spectra](../../findings/act0414-200/skydex/findings/code/muse-act0414-200/contrast.csv) lack comparable oxygen contrasts.
- The checker's NED calls returned HTTP 503. Independent NED XML searches covering 0.92′ around each center succeeded and have [request receipts](catalog/requests.csv). The partial Gaia orbit and exoplanet timeouts on ACT are inconclusive. The checker skipped literature by identifier. Field, programme, sky position and paper checks were performed separately. None of these screens proves priority.

For a local check, run `python3 research/verify.py` and `python3 research/ab/verify.py` from the repository root with the [spectral analysis packages](../../findings/act0414-200/skydex/findings/code/muse-act0414-200/requirements.txt) and PyYAML installed. The second command checks the signed samples, ALMA, Webb, lens calculations, both saved spectra and each file's hash prefix against the checker receipts.
