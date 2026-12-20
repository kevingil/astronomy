---
name: xray-swarm
description: Run an autoresearch-style agent swarm that hunts for new X-ray objects (pulsar candidates, X-ray-bright mergers, transients) in public archives using the xrayhunt CLI/MCP tools, and packages survivors for skydex.
---

# X-ray discovery swarm

For an existing shortlist use [finding-review](../finding-review/SKILL.md) for object novelty and the [upstream SkyDex skill](https://github.com/macrogrants/skydex/blob/main/report-astro-discovery.md) for report eligibility. Use the [separate position assessments](../../research/surveys/skydex/) even for known or shelved objects. Assign each related group once and keep the search footprint fixed.

When authorized to delegate, act as the **coordinator**. Split the
sky into work units, hand them to workers, merge their results, and decide what
survives. The harness is whatever agent runtime you are in (Claude Code
subagents, parallel sessions, anything with an Agent/Task tool); the tools are
`xrayhunt` (CLI, JSON out) or the `xrayhunt` MCP server.

## Event-list searches

For a Chandra search, divide work by independent fields. Before opening validation files, register the peak grid, merge radius, energy and grade cuts, exposure requirements, local controls, trial counts and chronological split. Carry the discovery aperture forward unchanged. Include the full peak ledger and all visits, even those with zero counts. Assign the surviving coordinates to [xray-vet](../xray-vet/SKILL.md) for reprocessing, response folding, variability tests and infrared/radio checks. Keep detection, novelty, variability and identification as separate decisions.

A single researcher can run the same checks in sequence. For a first pass on ACIS images follow the [harness guide](../../xrayhunt/README.md). Use `xrayhunt hunt chandra-recurrent-agn --manifest visits.csv --images images --out xrayhunt_runs/acis-01` for local data. Only enable archive downloads or live catalog screening when the task calls for them. Keep the planned field list and assigned ObsIDs fixed. Record the aimpoint, public date and any omitted visits. Use the event-list protocol above for follow-up.

Before a new search, check [the research register](../../research/) for overlapping fields, prior rejections and existing claims. Run the offline tests and the matching recovery benchmark. For pulsars, record both closest detection and masked first-ranked separation from `python results/blind_psr/check_rank.py`. For Chandra, `python tests/check_j094807.py PATH_TO_CHECKOUT` exercises the known seven-visit example. Select separate controls for new performance claims.

## Loop (repeat until the budget is spent or a round adds nothing new)

1. **Hypothesis.** Write one line in `xrayhunt_runs/journal.md`: what kind of
   object, which archive, which cut, and what result would make you stop.
   Freeze the cuts *before* looking at candidates.
2. **Shard.** Assign disjoint fields using `--offset` and `--limit` with a separate
   `--out` directory per unit. Verify target IDs and input hashes before merging.
   Keep all visits of a field together. Use the same seed and archive snapshot.
3. **Scout.** For Fermi, return row counts, annulus and shifted controls,
   `retry_fields`, and eligible groups with all detections. For Chandra, return
   `visits.csv`, `peaks.json`, `recurrent.json`, coverage gaps and incomplete checks.
   Run `xrayhunt verify RUN_DIR` and inspect the summary and any failure records.
4. **Skeptic workers** (parallel, one per surviving candidate). Use the
   `xray-vet` skill. A skeptic's job is to *kill* the candidate: find the
   catalogued identity, the artefact, the chance coincidence, the paper that
   already reported it.
5. **Merge.** Compare Fermi catalog rows to both row-based controls on
   complete fields with comparable coverage. Report grouped objects separately.
   For Chandra, multiply each local validation p-value by the total number of
   discovery peaks across all shards, cap at one and reapply the 0.001 cut.
   Count every tested position once per trial, including failed candidates.
   Log additional selection rounds. A population claim needs its own controls.
6. **Record.** Append to the journal: what ran, counts, errors, what died and
   why. Dead candidates stay in the ledger with the reason.
7. **Next hypothesis.** Tighten or loosen one cut, or switch strategy. Change
   one thing per round.

## Rules the coordinator enforces

- A lookup error is never a non-match. Units with errors are re-queued, not merged.
- Every number in a write-up comes from a file in `xrayhunt_runs/`, produced by
  one script. No hand-kept counts.
- Recover a known object blind before trusting a run (for fermi-unassoc: known
  MSPs that are *associated* in 4FGL should be found if you drop the
  unassociated cut; run that once per new strategy).
- Say "candidate" until independent data confirm it.
- Opening a PR to skydex is outward-facing: get the human's go-ahead first.

## Strategies available
| id | object | idea |
|---|---|---|
| `chandra-recurrent-agn` | recurrent X-ray peaks and possible galaxy associations | ACIS image search using early visits and fixed apertures on later visits |
| `fermi-unassoc` | millisecond / spider pulsar candidates | X-ray point sources in 95% ellipses of steady, curved, unassociated 4FGL sources |

Planned (add as `xrayhunt/strategies/<id>.py`): X-ray pairs in SDSS/Legacy
galaxy pairs (dual AGN / mergers), XMM multi-epoch variability vs eRASS1
(transients, new XRBs), soft-only sources without counterparts (isolated
neutron stars).
