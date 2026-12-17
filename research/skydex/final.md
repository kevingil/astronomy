# SkyDex observation reports · 17 December 2026 UTC

**12 packages passed local review. None was submitted.** They cover 24 positions and 23 findings. The [local queue](../../findings/queue.csv) now contains 15 reports covering 28 of the 54 positions. The original three reports retain their original SHA-256 hashes. The other 26 positions remain in research, with 21 holds and five declined claims.

A pass means the bounded observation has supporting measurements, the numerical checks and package validation passed, and the duplicate review found no conflicting report. Discovery priority, physical identity and distance remain separate [object assessments](../review/ledger.csv). All ten previously shelved discovery cases remain shelved.

## Decisions

| Queued report | Positions | What the check established |
|---|---:|---|
| [ACT J0414](../../findings/act-wide/skydex/findings/act-wide.md) | 2 | The doublet separation at 192 favors oxygen on both nights. Trial 4 survives a second subtraction and lies 8.07″ from ACT 200. Its weaker companion is sensitive to subtraction. |
| [SPT gas](../../findings/spt-gas/skydex/findings/spt-gas.md) | 3 | Resolved fits favor the fainter optical peak at 242. The nearest SPT-GMOS entries are 14.02″, 6.83″ and 4.45″ from 226, 242 and 84. Euclid and GALEX precedents are credited. |
| [SPT single lines](../../findings/spt-lines/skydex/findings/spt-lines.md) | 3 | Trial 225 is an alias of 379. Peaks 318 and 186 exceed all 1,502 control apertures in each split. Neither has a qualifying companion. |
| [SPT arc](../../findings/spt-arc/skydex/findings/spt-arc.md) | 1 | The carbon peak is offset from the brightest light. Euclid inspectors previously marked the region. The nearby SPT-GMOS spectrum has a different redshift. |
| [SPT plume](../../findings/spt-plume/skydex/findings/spt-plume.md) | 2 | One structure. The two oxygen profiles fall by 178 and 212 km/s. Masked hydrogen and oxygen remain strongest along the selected direction. |
| [J0148 peak 8](../../findings/j0148-offset/skydex/findings/j0148-offset.md) | 1 | The original and adjusted apertures give 2.24 and 4.88. The adjustment is exploratory. No second galaxy claim. |
| [J0224 west](../../findings/j0224-gas/skydex/findings/j0224-gas.md) | 1 | Two programs agree within 0.01″ in western offset. Neither the grism split nor the carbon search gives a further confirmation. The source-level ASPIRE comparison is incomplete. |
| [Carousel](../../findings/carousel-gas/skydex/findings/carousel-gas.md) | 1 | Four main oxygen fits give a mean redshift of 0.495621. Both older hydrogen tests failed. The known arc is at a different redshift. |
| [ESO 399-20](../../findings/eso399-gas/skydex/findings/eso399-gas.md) | 1 | Mean velocities from five nights agree within 1 km/s. The disk can explain both. Prior resolved-map coverage remains uncertain. |
| [Registered MUSE lines](../../findings/registered-lines/skydex/findings/registered-lines.md) | 4 | Five features repeat after field alignment. E0525 B failed and appears only in the controls. J0148 at 7382.5 Å is 9.6″ from peak 8. |
| [Chandra pilot](../../findings/chandra-pilot/skydex/findings/chandra-pilot.md) | 2 | Replaying the two contributing fields recovered peak 6 of 27 and peak 14 of 32. The latter is about 356″ from peak 8 in [PR 1825](https://github.com/macrogrants/skydex/pull/1825). |
| [Chandra survey](../../findings/chandra-survey/skydex/findings/chandra-survey.md) | 3 | F02 retains 76 counts in the archived processing table. F15 changed by −1 and +2 in ObsIDs 28303 and 28672. Individual causes are unresolved. The second F13 concentration contributes no events inside the nominal background ring within 2″ of its center. |

## Validation record

[Offline results for all 15 report hashes](validation.csv) · [Separate live catalog receipts for the 24 newly queued positions](catalogs.csv)

All 15 passed viewer and attachment checks. Eight reports triggered proximity flags. The offline run lists external catalogs as skipped because the live checks were run separately. The NED and SIMBAD columns in the receipts contain lists of separation in arcseconds, catalog name and catalog redshift where available. The Gaia column lists source IDs.

- The [official SkyDex checker](https://github.com/macrogrants/skydex/blob/3aa2f5ec4fde52785f876f9c48bd0bec74b2da62/scripts/check_finding.py) was run in a temporary mirror. All 15 reports were checked together with 1,425 published pages. New reports include measured viewer points, a position table, a file manifest and an offline Python check. The two length advisories concern older reports. The original three report files were left untouched.
- The separate coordinate scan covered all batch members. Of the published pages, 1,150 had usable point coordinates. E0489 had ten moving-object flags, the nearest 539.6″ away. There was no stationary match within 60″ for these 24 positions. The ACT and SPT flags within the queue involve distinct measurements in shared fields. The [subsequent three changed pages](https://github.com/macrogrants/skydex/compare/3aa2f5ec4fde52785f876f9c48bd0bec74b2da62...681d80ef153744bf569efb1eb2b2e4b4626ecfb2) have distant header positions. The search of 169 open pull requests used field aliases and paired coordinates in titles, descriptions and branch names. Embedded tables and alternate names can escape these checks.
- Live checks used the same report centers as the final files. The system CA bundle resolved the checker's certificate errors. Its SIMBAD service still failed. The IDIA mirror returned valid results for all 24 positions. The direct NED search used all results within 10.8″ and the new reports use those updated distances. The historical ledger retains its earlier NED values. The timed-out J0224 Gaia DR4 exoplanet check returned clear on retry.
- [Catalog receipts](catalogs.csv) record the independent checks. Seventeen fresh VizieR responses were verified, including two on retry. Seven remained incomplete. ESA Gaia DR3 returned the same source IDs as the [earlier valid VizieR cones](../review/vizier.csv) for every position. Empty cones indicate only that the specified catalog had no entry within the chosen radius.
- INSPIRE, arXiv and the linked field studies supplied literature context. OpenAlex rate-limited the refresh. The targeted checks cannot rule out unpublished work or earlier measurements in inaccessible source lists. Refresh the literature, catalogs and SkyDex comparisons on the filing date.
- All eleven original research checks and twelve package calculations passed. The two Chandra packages also replayed 22 level 2 event lists and alternate background rings. The ten F02 visits were checked against archived tables. No fresh CIAO reduction was performed. These checks do not constitute an independent reduction of every observation.

## Local verification

Run `python research/skydex/check.py` to reconcile the historical screen with the current queue. Run `python -m unittest discover -s tests` to check the queue hashes, evidence files and calculations. Each new report specifies the reproduction command relative to its own `skydex/` directory. The queue is local. Filing requires separate authorization.
