# Plan and findings so far (2026-12-13)

## Current tooling

This file records the original plan. For current commands and thresholds see the [harness guide](xrayhunt/README.md). The original 10/10 result measured field recovery. With pulsar labels hidden the current first-ranked positions fall within 3″ in 7/10 saved fields. The DR4 selection now uses 27.69 and rejects nonempty associations. Review [existing investigations](research/) before starting another run.

## Goal
Get Kevin (@kevingil) credited on [skydex](https://github.com/macrogrants/skydex) with a vetted
X-ray finding, while building reusable tools (CLI + MCP) and swarm skills rather than a custom harness.

## Findings so far

### skydex: how contributions work
- A contribution is one PR adding `findings/<id>.md` (from `findings/_template.md`), plus optional
  `findings/code/<id>/` scripts and tables (<= 500 KB each) and `findings/assets/<id>/` images (<= 150 KB).
- CI runs hygiene, viewer schema, internal duplicate and external catalog checks (SIMBAD, NED, Gaia DR3, ...).
  PRs from GitHub accounts older than 7 days auto-merge to `skydex.org/<id>`.
- Credit is the `discoverer: "Name (@handle)"` line. There is no separate contributor list.
- Required reading before a PR: `report-astro-discovery.md` (is it new, is it real, what exactly is
  claimed, controls, reproducibility). Failed lookups must never be counted as "no match".
- Follow-ups on other people's findings go in `findings/followups/<parent-id>/` and are also accepted.

### The X-ray gap is real
- About 6 of 796 findings are X-ray-led (two post-nova supersoft links, one recurrent hard source,
  an eRASS1 soft-source audit, a MAXI timing note, two Roman counterpart audits).
- None hunts pulsar candidates in unidentified Fermi fields, and none uses X-ray pairs for dual AGN or mergers.
- Others hit network limits on VizieR X-ray tables, so working archive tooling is itself an edge.

### Google-summary tools, verified
| Tool | Exists | Useful for X-ray? |
|---|---|---|
| StarWhisper (Yu-Yang-Li) | yes, Apache-2.0 | No. It's a collection of research projects (LLM, light curves, spectra, telescope scheduling), not a general swarm control plane |
| Astronomy-AI-Toolkit (rudrathegreat) | yes | Partly. It's a Claude Code plugin focused on pulsar timing; its `mcps/` are design docs, not implementations |
| spacesense | yes | No (tracking imagery) |
| B612 thor / precovery / adam_core, heliolinx | yes | No, Solar System moving objects only |
| astroquery / astropy / pyvo | yes | Yes, the base layer used here |

### StarWhisper: compete or contribute?
Contribute. A full competitor means an LLM, telescope scheduling and training data, which is a lab-scale effort.
Our differentiator is X-ray archive tooling, which StarWhisper does not have. Once a candidate is vetted,
offer `xrayhunt` to them as a skill.

### Data pulled
- Container network blocks the astronomy archives. A personal cloud environment
  "Astronomy archives (X-ray)" now exists with the archive hosts allowed; select it in project settings.
- First run on Kevin's Mac (2026-12-13), after fixing table/column names against live HEASARC TAP_SCHEMA:
  - **Smoke test (Crab):** 4XMM cone returns `5XMM J053431.2+220101` (HEASARC `xmmssc` is now 5XMM);
    known-checks find ATNF `PSR J0534+2200`, SIMBAD `V* CM Tau` (the Crab pulsar) and its Gaia DR3 source.
  - **Blind recovery check: 10/10.** The 10 most significant 4FGL-DR4 PSR/MSP sources passing the same
    cuts (minus the unassociated filter) all have >= 1 X-ray source in the 95% ellipse (5XMM 10/10, CSC 6/10,
    2SXPS 6/10, eRASS1 2/10), and every one is flagged as a known pulsar by both ATNF and SIMBAD. Zero
    lookup errors. Raw output: `results/blind_psr/blind.json`.
  - **The 40-field unassociated run was not done** (wrap-up requested). Next command:
    `xrayhunt hunt fermi-unassoc --limit 40 --out xrayhunt_runs/fermi_unassoc_r1` (~20-30 min; the blind
    check took ~5 min for 10 fields).
- **CDS Strasbourg (SIMBAD, VizieR) is degraded since 2026-12-07** (security incident). The toolkit now uses
  the SIMBAD CfA mirror and HEASARC copies of ATNF (`atnfpulsar`) and eRASS1 (`erass1main`).
- HEASARC `fermilpsc` is 4FGL-DR4 (7,195 sources). DR4 uses 14 one-year bins, so the 99% variability
  threshold is ~27.69, not the DR3 value 24.725 still used in `select()`; worth updating.
- System Python 3.9 is too old (the package needs >= 3.10); `uv venv -p 3.12` works.

## First case: X-ray counterparts of unassociated Fermi sources (pulsar candidates)
1. Select 4FGL unassociated sources: |b| >= 10 deg, 95% semi-major <= 0.08 deg, steady (variability index
   <= 24.725), curved spectrum (>= 3 sigma). These are the classic millisecond-pulsar hunting ground.
2. Find X-ray sources inside each 95% ellipse in 4XMM, CSC, Swift 2SXPS and eRASS1. Use an annulus from
   1x to 2x the ellipse as the chance-coincidence control.
3. Run known checks on each X-ray source (SIMBAD, Gaia DR3, ATNF) and log errors separately.
4. Run a blind recovery test first: known MSPs that 4FGL already associates must come back.
5. Vet the survivors with `skills/xray-vet` (literature search for TRAPUM, FAST and MeerKAT discoveries,
   cross-catalog consistency, quality flags, X/gamma flux ratio).
6. Write up one finding (or one batch finding) with `discoverer: "Kevin (@kevingil)"` and
   `claim_type: new discovery`, using the word "candidate". Open the skydex PR only after Kevin approves it.

## Next strategies
- X-ray pairs in close galaxy pairs (dual AGN / merger candidates).
- 4XMM multi-epoch vs eRASS1 variability (new transients and X-ray binaries).
- Soft-only X-ray sources with no counterpart (isolated neutron star candidates).

## Running it
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e '.[mcp]'
xrayhunt cone 4xmm 83.633 22.014 --radius 60        # smoke test (Crab)
xrayhunt hunt fermi-unassoc --limit 40
claude mcp add xrayhunt -- xrayhunt-mcp
```
Table and column names in `xrayhunt/registry.py` were checked against the live services on 2026-12-13.
