# Can these observations go to SkyDex?

17 December 2026 UTC · [All 50 decisions](positions.csv) · [Object novelty ledger](../review/ledger.csv) · [Existing submission queue](../../findings/queue.csv)

**All 12 reports covering 24 positions passed local review and are queued.** [Final checks and report links](final.md) · [Full local queue](../../findings/). Nothing was filed. The other 21 holds and five declined claims remain in research. The four positions already queued at the start were outside this screen.

The [official reporting skill](https://github.com/macrogrants/skydex/blob/main/report-astro-discovery.md) permits candidates, measurements, recoveries and well-supported negative results. Its [template](https://github.com/macrogrants/skydex/blob/main/findings/_template.md) allows an unknown object type. A known host can have a reportable measurement. An uncertain distance limits what we can claim about the object. It does not by itself invalidate a repeatable sky signal.

For this review, **prepare** means that the retained evidence supports a specific observation worth writing up, subject to the named checks. **Hold** means an unresolved issue could materially change even that limited claim. **Decline** means the current claim fails a test. This does not rule out a physical source. Keep such failures in the search accounting. An isolated failed detection rarely supports a useful standalone null result.

## Original recommendations

The table preserves the original assessment and the checks requested at that point. The two plume coordinates describe one structure. The four registered positions carry five line measurements.

| Report key | Positions | Defensible scope | Main limit |
|---|---:|---|---|
| [spt-gas](../spt-ne/) | 3 | SPT 226, 242 and 84. Gas at z ≈ 0.40974, 0.32047 and 0.41259 respectively. | Credit the nearby UV source and [earlier Euclid detections](../spt-ne/perimeter/priority/field/epochs/). Compare previous spectroscopy before claiming a new assignment. |
| [chandra-survey](../xray/) | 3 | [F02-003](../f02-003/) leads with 76 retained events against 1.86 expected over ten visits. F15-031 and F13-027 have 32 and 29 events in the follow-up apertures. | Report processing differences and selection losses. Reconcile 31 versus 32 for F15-031. No secure counterpart, distance or class. |
| [spt-plume](../deblend/) | 2 | One extended gas structure near z ≈ 0.431 with a velocity gradient over 3–11″. | Earlier peaks 14 and 236 and the later plume map trace one investigation. No stripping or second galaxy claim. |
| [act-wide](../act-dr11/wide/) | 2 | ACT 192 doublet and ACT 4 repeated 8566 Å feature. | The first distance is conditional. The second feature does not establish another image of ACT 200. |
| [spt-lines](../spt-ne/isolated/) | 3 | SPT 379 at 7059 Å and [318 and 186](../confirmation.md) at 7025 Å. | Count trial 225 only as an alias of 379. A wavelength coincidence cannot establish lensing. |
| [spt-arc](../spt-ne/carbon/) | 1 | SPT 95 candidate gas redshift near 2.6627. | Credit the [published arc selection](../spt-ne/carbon/priority.md). Verify which component has previous spectroscopy. |
| [registered-lines](../review/ten/) | 4 | Five recurring wavelengths at E0489, J0148, H in SN Nancy and J0100 southwest. | Show the original and registered extractions, failed controls and selection history. Keep the individual line identities open. |
| [j0148-offset](../peak-8/) | 1 | Peak 8. Repeated oxygen offset from JWST entry 5988. | Disclose the original aperture failure. This location differs from the 7382.5 Å measurement. |
| [chandra-pilot](../review/ten/xsummary.csv) | 2 | BOSS1244 SW 6 and AT 2024qfm field 14. Repeated concentrations with 75 and 33 events before the edge exclusion. | Retain 75 and 32 after the cut. Distinguish the latter from [peak 8](https://github.com/macrogrants/skydex/pull/1825). |
| [j0224-gas](../repeat-ifu/) | 1 | Two Webb programs recover line emission 1.7″ west of J0224 near z ≈ 6.5211. | ASPIRE object comparison incomplete. Cite prior quasar work. No established satellite or priority. |
| [carousel-gas](../more-muse/des0603/) | 1 | Oxygen and Hβ at a knot near z ≈ 0.49562. | Disclose both failed older Hβ checks and the projection near member 2667 and a known background arc. |
| [eso399-gas](../more-muse/eso399/) | 1 | Hα and [N II] velocity agreement in a northern knot across five nights. | The host disk can explain both. Compare published velocity maps before asserting any additional measurement. |

If prior work already contains the same result, credit it and reassess whether an independent recovery adds information. Drop a redundant report. If a group mixes reduction methods, describe each selection and its denominator separately. An entry with two reference positions for one structure is still one finding.

## Why the other positions stop

- The [targeted review](../review/ten/) left ten objects shelved for discovery. Nine have support for observations. E0525 B failed the fixed threshold, with contrast 3.59 against 5.
- F13-011, F13-016, F12-014 and F13-026 fail the recorded detector-edge test. These four and E0525 B are the five declines.
- The 21 holds include source confusion, atmospheric residuals, missing spatial checks, exposure sensitivity, archival records without enough local controls and a known quasar pair that may already be listed as a pair. Each row specifies the test that would change its status. A missing host alone was never a reason to hold a repeatable X-ray source.

## What was verified

The review used [SkyDex guidance at f816612](https://github.com/macrogrants/skydex/blob/f8166124b5e19dff860038f1dcb30f5f8a0bb436/report-astro-discovery.md), the [previous coordinate scan](../skydex-review.md) and [catalog results](../review/). The [changes since that scan](https://github.com/macrogrants/skydex/compare/13dab0b9bd1ec89c7ee23ef0e6d87d5fea751b32...f8166124b5e19dff860038f1dcb30f5f8a0bb436) affected eight top-level finding pages. Six had header coordinates, all at least 2.67° from these positions. Two lacked usable points.

I screened 168 open PR titles, descriptions and branch names for selected field aliases and paired coordinates rounded to three decimals. I also compared the 122 X-ray positions in the real-source table of [PR 1333](https://github.com/macrogrants/skydex/pull/1333) against all 50 positions. The nearest was 437.85″ away. No obvious duplicate surfaced. [Earlier proximity flags](../skydex-overlaps.csv) remain for four COSMOS positions. Forty involve moving objects and one is 48.6″ from E0525 B. This is a partial screen. Embedded batches and aliases can be missed.

I reran 11 existing offline checks covering ACT 192, SPT 226, the joint SPT analysis, the single-line survey, peak 242, the carbon arc, the SPT survey, the repeated Webb IFU study, Carousel, J0100 and ESO 399-20. All passed their local consistency tests. The [ten follow-ups](../review/ten/) and [Chandra visit list](../xray/visits.csv) supplied the remaining repeat and detector checks where available. This pass did not independently reprocess all 50 datasets or refresh every literature search. Unavailable services and incomplete source lists remain limitations.

## Reuse

Run `python research/skydex/check.py` from the checkout root. It checks the original 50 positions, queue assignments and evidence files. The assessment column records the initial decision. The queued_as field in the group output records the actual handoff. Use `python research/skydex/check.py --report chandra-survey` to pass a single group, with coordinates and limits, to the current upstream skill. Paths in the CSV are relative to `research/`.

Before filing, rerun the relevant catalogs, preprint and literature checks, compare source-level tables, check SkyDex and open PRs again, disclose unavailable checks, reproduce the numbers and run the official checker on the final report. The reporting skill is maintained upstream. This directory records a dated assessment and does not replace it. Publication requires authorization.
