# Review of the 54 existing positions

[SkyDex observation review of the original 50 positions](../skydex/) · Object novelty and publication eligibility are separate decisions.

17 December 2026 · [Decision ledger](ledger.csv) · [Local queue](../../findings/queue.csv) · [Review skill and checklist](../../skills/finding-review/SKILL.md)

The local queue covers 28 positions in 15 reports. None has been submitted. The other 26 positions remain in research. [Final checks on the 12 additional reports](../skydex/final.md) cover 24 positions. **No position yet has a confirmed new physical identity, established physical form and a secure distance together.** This review used the original positions throughout.

## Original three reports

| Report | Supported measurement | What remains open |
|---|---|---|
| [ACT 200](../../findings/act0414-200/) | Compact oxygen emission on two nights, z ≈ 0.71085 | Host and lensing. Nearest SIMBAD entry is 6.82″ away at z ≈ 0.190. |
| [SPT A and B](../../findings/spt0411-inner/) | Two gas peaks 6.53″ apart at z ≈ 0.9219 | The spiral was previously flagged. Multiple imaging, a common source and two separate galaxies remain unproven. |
| [J0454 SW](../../findings/j0454-sw/) | Compact line emission consistent with z ≈ 6.333 | Single visit. Hβ missed the original threshold. SIMBAD identifies the nearby quasar at 1.72″. |

The [offline checker and duplicate screen](../skydex-review.md) covered these specific report versions. The queue pins each report by SHA-256. Check associated assets separately. Before filing, rerun SkyDex against the current repository and open PRs, check batch attachments and refresh external source-level comparisons. Record remaining gaps. A clear offline check only supports the stated scope.

## Object assessments for the other 50

The [ten targeted checks](ten/) are complete for the available evidence. None of these 54 positions remains in the automatic follow-up queue. The results include both successful measurements and rejected hypotheses. The ledger links to the original case IDs and records the new triggers.

Use `disposition` and `report_id` to check the submission queue. The `stage` field retains the object assessment for all 50, including the 24 now in observation reports. Only the original four positions have stage `Queued`. The ledger preserves [case decisions](../cases.csv), with aliases resolved to the original case IDs. Open a single row to see the reason, next test, evidence path, redshift basis, model distance, observed form and catalog flags. In grouped cases use the named component only.

| Stage | Positions | How to proceed |
|---|---:|---|
| [Shelved after targeted review](ten/) | 10 | Nine now contribute to observation reports. Reopen discovery review only with new evidence. |
| Hold | 26 | A specific prerequisite is missing or a validation test failed. |
| Gas only | 7 | There is evidence for emitting material. A distinct physical object or new measurement still needs substantiation. |
| Known | 4 | Prior identification or highlighting prevents an unqualified discovery claim. |
| Watch | 3 | Reassess if new observations or improved source separation become available. |

**Highest-value unresolved checks**

- [J0224 west](../repeat-ifu/) has two independent JWST gas measurements near z = 6.5211. The broad IDIA query returned AllWISE J022426.53−471129.3 at 1.573″. The quasar lies 1.626″ away in SIMBAD. These do not resolve the western component. Rechecking the [survey paper](https://arxiv.org/pdf/2602.04979) and [clustering paper](https://arxiv.org/pdf/2602.04974) did not provide a complete source-level cross-match. The latter's data availability statement refers readers to the corresponding author. Compare ASPIRE and GA-NIFS source lists and the Prieto-Jiménez analysis when accessible. No contact was made.
- [Carousel optical 2](../more-muse/des0603/) has repeated gas evidence near z = 0.49562. Both older Hβ tests failed. Resolve the knot against the background arc and test its connection to member 2667.
- [SPT 226](../spt-ne/kinematics/) has four gas lines near z = 0.40974, a UV catalog entry at 0.986″ and no separate optical peak in either visit split. Deblend the spiral and compare stellar velocities before assigning a host.
- [ACT 192](../act-dr11/wide/identity/) has repeat apparent elongation. Its z = 1.14654 and distance depend on the [O II] interpretation. Test Hβ and [O III] in the near infrared.
- [F02-003](../f02-003/) retains 76 counts against 1.86 expected. The visits postdate the CSC 2.2 cutoff. A deeper image and a spectrum of a securely registered counterpart would address distance and class.

Distances and lookback times use the [original Planck18 calculation](../confirmation.md). Read the basis with each value. A hypothetical line identification gives a hypothetical distance. The two DESI positions are already cataloged quasars. Their common reported redshift does not establish binding. SPT trials 14 and 236 and the southern plume are linked in one group. The two 7025 Å peaks also share one test.

## Catalog coverage and limits

| Check | Result | Evidence |
|---|---|---|
| NED | Previous 54 checks retained. Four positions within 1″ of entries, including SPT 226, the southern plume and both DESI quasars. | [Earlier snapshot](../confirmation.csv) |
| SIMBAD | 54 valid cones of 10.8″ through IDIA. 21 with rows, 33 empty, none within 1″. All 29 earlier failures now have results. | [Attempts, IDs and redshifts](simbad.csv) |
| VizieR | 54 valid Gaia DR3 cones of 10″ through CfA. 15 with rows, 39 empty. Only the DESI pair has entries within 1″. | [All attempts, including initial parser failures](vizier.csv) |
| ESA Gaia DR3 | Separate service, same release. Counts at 10″ agree at all 54 positions. Native epoch and VizieR J2000 separations can differ. | [Five batched responses](gaia-esa.csv) |
| X-ray | ESA Sky returned 76 valid cones across 19 positions and four tables at 18″. One nearby entry, 2CXO J010025.2+280424 at 16.0515″ from F00-012. Association uncertain. | [NASA failures and ESA results](xray.csv) |
| SkyDex | 41 proximity flags at four COSMOS positions. Forty involve moving targets. The stationary report is 48.6″ from E0525 B. | [Overlap list](../skydex-overlaps.csv) |

The [VizieR mirror probes](vizier-probes.csv) include a broad 4″ lookup for J0224 west and targeted checks. A complete all-table VizieR comparison remains open. Broad CfA lookups timed out or returned incomplete data. Gaia preferentially detects optical point sources. For extended emission, faint or blended hosts and line components, compare survey-specific tables, spectra and papers. A catalog may already list a host without identifying a particular knot. Empty results never establish priority.

HEASARC returned HTTP 404 even for the availability endpoint. The [ESA fallback](xray.py) used Chandra CSC 2.1.1, XMM EPIC, Swift 2SXPS and eROSITA eRASS1 main. Releases and footprints vary, especially for eRASS1. An empty query says nothing about detections outside the survey coverage or after its cutoff. Use the latest successful attempt per position and service. Hashes apply to each original response, shared by rows in a batch.

## Reproduce the decisions

From the repository root run `python research/review/build.py` to validate the local queue and regenerate the ledger offline. Run `python -m unittest discover -s tests` for the tests. Use the [skill](../../skills/finding-review/SKILL.md) to dispatch research checks or refresh the two service logs. The historical [assessment](../confirmation.csv) remains unchanged. Use new files for another epoch.

The ESA comparison queried `gaiadr3.gaia_source` at `https://gea.esac.esa.int/tap-server/tap/sync`. For each inclusive range of one-based input rows, select up to 800 source_id, ra and dec rows in the union of 0.0035° ICRS cones. No batch reached the cap. The build script applies the 10″ cut locally. The X-ray script uses at most nine positions per request and reuses completed ESA queries for this fixed cohort.
