# SkyDex candidate review · 17 December 2026

[SkyDex observation review of the original 50 positions](skydex/) · Object novelty and publication eligibility are separate decisions.

**Catalog update** · The [current ledger](review/) supersedes the SIMBAD and VizieR coverage counts in this earlier assessment. The original results remain below for reproducibility.

[Submission guidance](https://github.com/macrogrants/skydex/blob/13dab0b9bd1ec89c7ee23ef0e6d87d5fea751b32/report-astro-discovery.md) · [All 54 positions](confirmation.csv) · [External catalog review](confirmation.md) · [SkyDex proximity flags](skydex-overlaps.csv)

Three candidate reports covering four positions passed the offline SkyDex checker. This supports submission for review. It does not establish first discovery or guarantee acceptance.

| Report | Scope of the supported claim | Limit |
|---|---|---|
| [ACT 200](../findings/act0414-200/) | Compact emission at z ≈ 0.71085 in two nights of MUSE spectroscopy | Host identity and lensing unknown |
| [SPT A and B](../findings/spt0411-inner/) | Two oxygen peaks at z ≈ 0.9219, 6.53″ apart | Previously flagged spiral. No proof of multiple imaging or two new galaxies |
| [J0454 SW](../findings/j0454-sw/) | Compact oxygen and hydrogen emission 1.78″ from the quasar, candidate z ≈ 6.333 | One JWST visit. Hβ missed the original threshold |

[J0224 west](repeat-ifu/) is a strong additional gas measurement. The ASPIRE source-level comparison is incomplete. [Carousel optical 2](more-muse/des0603/) is also a candidate gas measurement. The older spectra failed the full three-line test. Neither has been through this three-package check.

## Scope of the ledger check

We verified the Git blob hashes for 1,419 top-level finding pages at [SkyDex revision 13dab0b](https://github.com/macrogrants/skydex/tree/13dab0b9bd1ec89c7ee23ef0e6d87d5fea751b32). Of those, 1,146 had usable point coordinates. The position scan used a 60″ radius for stationary reports and 2° for moving reports. The 41 proximity flags affect four COSMOS positions. Forty involve moving reports. The other lies 48.6″ from E0525 B. Proximity does not show a duplicate. The scan does not cover every row embedded in batch attachments. We also screened the titles, bodies and branch names of 168 open pull requests for field designations and selected aliases, without an apparent duplicate of the three reports.

We ran the repository checker with the three local reports staged together. Each report was checked against the 1,419 published entries plus the other two local reports. The summary below is the original offline output. External checks are separate. The earlier NED and SIMBAD records cover all four positions in the three reports. NED covered all 54 positions, while SIMBAD covered 25 in that review. Fresh VizieR requests failed. Repeat catalog and literature checks on the filing date and disclose any gaps. No submissions were sent.

## skydex check summary

### `findings/muse-act0414-200.md` (`id: muse-act0414-200`, `kind: Compact emission-line source`, `sha256:35d3e5890238fc41…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1421 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/muse-act0414-200` |
| Code & calculations | **CLEAR** | 24 file(s) attached (544 KB total) |
| Readability (advisory) | **ADVISORY** | body is 955 words (target ~250-500 words; move exhaustive tables/logs to findings/code/<id>/) |
| External catalogues | **SKIPPED** | offline mode |

### `findings/muse-spt0411-inner.md` (`id: muse-spt0411-inner`, `kind: Spatially resolved gas redshift and candidate association`, `sha256:a12afc1378137897…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1421 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/muse-spt0411-inner` |
| Code & calculations | **CLEAR** | 25 file(s) attached (714 KB total) |
| Readability (advisory) | **OK** | 418 words |
| External catalogues | **SKIPPED** | offline mode |

### `findings/jwst-j0454-sw.md` (`id: jwst-j0454-sw`, `kind: Compact emission-line source`, `sha256:2948ef4988bfcca3…`)

| Check | Result | Detail |
| --- | --- | --- |
| Internal skydex dedup | **CLEAR** | 0 matches across 1421 existing finding(s) |
| Viewer schema | **CLEAR** | `viewer: figure` validated for `skydex.org/jwst-j0454-sw` |
| Code & calculations | **CLEAR** | 35 file(s) attached (337 KB total) |
| Readability (advisory) | **ADVISORY** | body is 1063 words (target ~250-500 words; move exhaustive tables/logs to findings/code/<id>/) |
| External catalogues | **SKIPPED** | offline mode |

