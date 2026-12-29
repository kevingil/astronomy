---
name: finding-review
description: Assess whether an astronomical object is new. Coordinate catalog checks, discovery priority, distance, observed form and research holds. Hand off publication questions to the upstream SkyDex skill.
---

# Review object novelty

Work only on the supplied positions. One coordinator owns the cohort, service logs and discovery decisions. Use subagents only when authorized. The same steps work sequentially. Do not send a submission or contact authors without authorization.

## Choose the question first

- **Is this a new object?** Use this skill. Record the detection, identity, priority, distance and form separately. Reserve “known” for a verified prior identification. A shelved object may be real and its priority unresolved.
- **Can this observation go to SkyDex?** Use the official [report-astro-discovery skill](https://github.com/macrogrants/skydex/blob/main/report-astro-discovery.md) directly. Fetch its current version and template through the GitHub connector or repository tools. Do not vendor a second copy. If unavailable, report that gap and identify any dated guidance used. A narrower finding can survive a failed discovery claim.
- **Both questions?** Give two decisions. After a novelty-only review, flag promising measurements and offer the separate SkyDex review. When already requested, perform it in the same pass. Include shelved and cataloged positions. Do not reopen the discovery search or infer a submission decision from the discovery stage.

For SkyDex pass the position, aliases, actual measured result, controls, contrary evidence, known sources and open checks. Group repeated detections before distributing work. Track a separate [claim assessment](../../research/surveys/skydex/) per position. For this repository use `python research/skydex/check.py --report spt0411-euclid-pair` to get one compact group. The discovery lease commands below handle the novelty queue only. Keep publication and external contact subject to explicit authorization.

## One object or single localized sky region per finding

Every entry in `findings/<slug>/` and every SkyDex submission PR must cover **one distinct astronomical object** or **one physically grouped / localized sky system in the same small region of the sky** (such as a star cluster, galaxy cluster, interacting binary, host galaxy + transient, close pair, overlapping superposition, or gravitationally lensed multiple images of the same source). **Never bundle unrelated objects from different parts of the sky** into a single `findings/` folder or SkyDex PR—file each object separately and cross-reference any shared search program or cohort in the text.

## Before moving research into findings

Record what changes for another observer, which competing explanation was tested, and what remains uncertain. Keep a comparative measurement, useful bound or testable identification distinct from the detection itself. Repeating an extraction or passing the package checker alone does not establish scientific value. Require a reproducible path from observations to the primary measurement and label reused exposures. Group homogeneous detections from one search and track every held position in research. When replacing a queue, preserve the draft provenance and update the ledger and links. See the [worked example](../../research/surveys/assessment/).

## Start small

1. Read the [current review summary](../../research/surveys/review/README.md) or the supplied cohort summary. Freeze the input revision. Reuse the ledger and query logs. Do not scan unrelated field reports, download images or start a new blind search.
2. Group aliases, multiple peaks of one source, repeat visits and joint claims. Define what would change the decision and the available time, bytes and request budget. Stop if the necessary data are unavailable. Use one shared database on a local filesystem. For separate machines have the coordinator run the commands and distribute only the returned JSON.
3. Run from the checkout root. The coordinator script uses Python 3.10+ and the standard library. For another checkout supply `--ledger PATH --state PATH` to every invocation. The CSV needs unique `name`, `ra` and `dec` in ICRS degrees, `disposition` (queued or research), `group`, `stage`, `reason`, `next_test`, `evidence` and `case_id`.

```sh
review=skills/finding-review/scripts/review.py
python "$review" status
python "$review" claim --worker analyst-1 --seconds 1800
```

A claim reserves one group atomically. Give the worker the returned positions, one test and a budget. Use `--group 'J0224 west'` for a specific research group when its prerequisite has changed. Automatic selection considers only `Reopen` groups. Queued positions are excluded. No token means no work was leased. Use a lease long enough for the test. A crashed worker's lease expires. A changed ledger group invalidates its old token.

## One checklist per group

- [ ] **Identity** — Verify coordinates, frame, epoch, precision, uncertainties and aliases. Read the cited case and its next test first. Log shared targets once.
- [ ] **Detection** — Separate selection from independent evidence. Record exposure IDs, thresholds, negative controls, outliers, failed splits, aperture changes and trial counts. Use [spectra](../emission-line-vet/SKILL.md), [imaging](../infrared-vet/SKILL.md) or [X-ray](../xray-vet/SKILL.md) as needed.
- [ ] **Catalogs** — Check SIMBAD, NED for extragalactic targets, VizieR tables relevant to the claim, original survey lists and field-specific catalogs. Include CSC and suitable XMM, Swift or eROSITA releases for X-rays. Check footprint, release date, angular resolution and proper motion. A successful empty cone is limited to that query. Resolve offsets using positional errors and source extent. Do not treat a 1″ flag as a universal identity test.
- [ ] **Priority** — Search by coordinate, aliases, host, field, wavelength and redshift. Read source tables, figures, preprints, survey releases, SkyDex reports, batch attachments and open PRs. Distinguish a known source, a new measurement and an unconfirmed association. Record inaccessible tables explicitly.
- [ ] **Distance** — Record the lines, competing identifications, redshift basis, uncertainty and cosmology. Keep a conditional distance conditional. Never transfer the distance of a projected neighbor or a foreground lens.
- [ ] **Form** — Compare to the local PSF, blends, detector artifacts and independent visits. Distinguish apparent emission morphology from stellar structure, lens multiplicity and physical classification.
- [ ] **Decision** — Cite evidence, failure conditions, the strongest counterargument and one test that could change the outcome. Retain failed and unavailable checks. A narrower measurement may be reportable while physical identity remains open.

## Catalog work

The coordinator runs one writer per service log. Install `requests` for the network helpers. Use these commands for an authorized refresh. Use a new log for a new epoch, service version, radius or changed query. Never overwrite a historical log.

```sh
scripts=skills/finding-review/scripts
python "$scripts/catalogs.py" research/confirmation.csv xrayhunt_runs/simbad.csv --workers 2
python "$scripts/vizier.py" research/confirmation.csv xrayhunt_runs/vizier.csv --workers 2
```

Inputs need `name,ra,dec`. Use `--only 'ACT 200'` to limit a run. Successful rows are reused by name and coordinates. Failed requests can be retried by rerunning the same command after a service change. Check a known source first after outages. SIMBAD queries 10.8″ through IDIA then CfA. VizieR covers **Gaia DR3 only** within 10″ through CfA. Broader and specialist checks are separate. Preserve host, parameters, UTC, response hash, IDs, separations, errors and possible truncation. Suspend a failing service and use another verified archive. Never spend a worker per mirror.

## Close the selected list

When asked to confirm an existing list, complete the targeted tests in the same review. Treat a successful catalog query as one step. For each group, check whether the relevant public products cover the actual target, verify registration with independent references and run the measurement if possible. Record release dates, unavailable services and attempted alternatives. Distinguish rejection of a particular association from rejection of the underlying signal.

Give every selected object a discovery decision and explain the evidence. Record a verified prior identification, support a defensible novelty claim, reject a contradicted interpretation or shelve an unresolved claim with its precise reopening condition. Reconcile the original selection against the final ledger. Do not leave selected rows in automatic dispatch when the prerequisite is external. See the [worked ten-position review](../../research/surveys/review/ten/).

## Return evidence

Use a distinct worker file containing the inputs, method, result, citations, any missing evidence and proposed next test. Keep large raw assets outside version control. Use `blocked` for missing prerequisites, `hold` for an inconclusive test or `evidence` for a completed check.

```sh
python "$review" finish --worker analyst-1 --token "$token" --outcome evidence --evidence "$file"
python "$review" status
```

Only the current owner can finish a live lease. The database stores the evidence path and digest. Reopen a blocked test only after a concrete change with `python "$review" retry --group "$group"`. The coordinator reviews the returned file and updates the research ledger. Route any requested publication review through the separate SkyDex handoff above. Filing is a separate action. No worker command modifies the submission queue.
