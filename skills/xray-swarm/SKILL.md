---
name: xray-swarm
description: Run an autoresearch-style agent swarm that hunts for new X-ray objects (pulsar candidates, X-ray-bright mergers, transients) in public archives using the xrayhunt CLI/MCP tools, and packages survivors for skydex.
---

# X-ray discovery swarm

When authorized to delegate, act as the **coordinator**. Split the
sky into work units, hand them to workers, merge their results, and decide what
survives. The harness is whatever agent runtime you are in (Claude Code
subagents, parallel sessions, anything with an Agent/Task tool); the tools are
`xrayhunt` (CLI, JSON out) or the `xrayhunt` MCP server.

## Event-list searches

For a Chandra search, divide work by independent fields. Before opening validation files, register the peak grid, merge radius, energy and grade cuts, exposure requirements, local controls, trial counts and chronological split. Carry the discovery aperture forward unchanged. Include the full peak ledger and all visits, even those with zero counts. Assign the surviving coordinates to [xray-vet](../xray-vet/SKILL.md) for reprocessing, response folding, variability tests and infrared/radio checks. Keep detection, novelty, variability and identification as separate decisions.

This is a manual archive workflow. The current CLI hunt strategy is listed below. A single researcher can run the same checks in sequence when delegation is unavailable or unauthorized.

## Loop (repeat until the budget is spent or a round adds nothing new)

1. **Hypothesis.** Write one line in `xrayhunt_runs/journal.md`: what kind of
   object, which archive, which cut, and what result would make you stop.
   Freeze the cuts *before* looking at candidates.
2. **Shard.** Split the target list into units of ~10 fields
   (e.g. `xrayhunt hunt fermi-unassoc --limit N` then slice `targets.ecsv`,
   or split by Galactic longitude). One unit per worker.
3. **Scout workers** (parallel). Each runs the strategy on its unit and returns
   only: counts in/out of ellipse, annulus-control expectation, lookup errors,
   and the top rows of `candidates.json`. No interpretation.
4. **Skeptic workers** (parallel, one per surviving candidate). Use the
   `xray-vet` skill. A skeptic's job is to *kill* the candidate: find the
   catalogued identity, the artefact, the chance coincidence, the paper that
   already reported it.
5. **Merge.** Coordinator compares real vs control counts across all units. If
   the in-ellipse count is not clearly above the annulus expectation, the
   population claim is chance; say so and keep only individually vetted cases.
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
| `fermi-unassoc` | millisecond / spider pulsar candidates | X-ray point sources in 95% ellipses of steady, curved, unassociated 4FGL sources |

Planned (add as `xrayhunt/strategies/<id>.py`): X-ray pairs in SDSS/Legacy
galaxy pairs (dual AGN / mergers), XMM multi-epoch variability vs eRASS1
(transients, new XRBs), soft-only sources without counterparts (isolated
neutron stars).
