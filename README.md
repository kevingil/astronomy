# Astro

Observations, measurements and reproducible searches for astronomical sources. The [research register](research/) keeps unresolved cases, known matches and rejected tests available for follow-up.

## Findings

[All 15 locally queued reports](findings/) cover 28 positions. [See the 12 latest reports and validation results](research/skydex/final.md). None of the queued reports has been submitted.

| Image | Title | Description | Folder |
| --- | --- | --- | --- |
| [<img src="findings/act0414-200/skydex/findings/assets/muse-act0414-200/field.webp" width="240" alt="Oxygen emission in the ACT field">](findings/act0414-200/) | **ACT J0414 emission knot** | **Ready for submission.** Two nights support compact gas emission at z ≈ 0.71085. Its host and lensing status are open. | [Read investigation](findings/act0414-200/) |
| [<img src="findings/spt0411-inner/skydex/findings/assets/muse-spt0411-inner/field.webp" width="240" alt="Two oxygen peaks across the central galaxy">](findings/spt0411-inner/) | **SPT J0411 inner pair** | **Ready for submission.** Two regions share a gas redshift near 0.9219. Their identity remains open. | [Read investigation](findings/spt0411-inner/) |
| [<img src="findings/j0454-sw/skydex/findings/assets/jwst-j0454-sw/sky.png" width="240" alt="JWST continuum, oxygen map and line profiles at J0454 SW">](findings/j0454-sw/) | **J0454 SW** | **Ready for submission.** Three JWST lines support a candidate emitter at z ≈ 6.333 behind a known quasar. One visit. Host and discovery priority remain open. | [Read investigation](findings/j0454-sw/) |
| [<img src="findings/chandra-j232121-115415/images/events.png" width="240" alt="Two Chandra event maps and the CFHT optical image">](findings/chandra-j232121-115415/) | **J232121.35+115414.9** | Eight Chandra observations point to a faint optical source in older CFHT images. We reported the candidate association to [Skydex](https://github.com/macrogrants/skydex/pull/1825). Its nature and distance remain unknown. | [Read investigation](findings/chandra-j232121-115415/) |

## Open research

[Submission queue](findings/queue.csv) · [Current assessment ledger and catalog checks](research/review/)

- [ALMA and MUSE searches](research/ab/) include signed trials, prior identifications and the lens geometry test.
- [Research handoffs](research/) include J0148 peak 8, F02-003 and previously cataloged galaxies with potential redshift measurements.
- [Search register](research/REGISTER.md) lists what repeated, why a claim stopped and what could change the decision. [Download the CSV](research/cases.csv).
- [Next searches](research/next/) lists public ALMA and MUSE observations, prior reports and tests to run before interpreting a signal.

Start work in `research/`. When a claim is ready to share, put the report and reproducible evidence under `findings/<project-name>/` and add it above. Keep a link to any public submission in the report.

## Skills

| Skill | When to use it | What it does |
| --- | --- | --- |
| [finding-review](skills/finding-review/SKILL.md) | Is this object new? | Coordinates checks of identity, priority, distance and form. Unresolved cases can be shelved. |
| [SkyDex report-astro-discovery](https://github.com/macrogrants/skydex/blob/main/report-astro-discovery.md) | Can we report this observation? | Use the upstream skill. See the separate [50-position review](research/skydex/) for candidate measurements and remaining checks. |
| [xray-swarm](skills/xray-swarm/SKILL.md) | Starting an X-ray search across many fields | Divides the search into fields, sets selection criteria, and reserves observations for independent checks. Records which candidates passed or failed and why. |
| [xray-vet](skills/xray-vet/SKILL.md) | Evaluating one X-ray candidate | Checks catalogs and prior reports, tests for detector artifacts, and assesses the evidence for variability, pulsations, and possible counterparts. |
| [emission-line-vet](skills/emission-line-vet/SKILL.md) | Checking faint galaxies and possible lensed images | Isolates oxygen and hydrogen lines, tests nearby contaminants and checks whether a lens model explains repeated images. |
| [infrared-vet](skills/infrared-vet/SKILL.md) | Checking for infrared light at a known position | Calibrates images with field stars, measures flux at the target and comparison positions, and tests whether noise or nearby sources could explain the signal. |

The [X-ray visit test](skills/xray-vet/references/low-count.md#reproduce-a-temporal-diagnostic) and [infrared photometry guide](skills/infrared-vet/references/photometry.md) include examples that run offline with Python, NumPy, and SciPy.

## Research tools

The [xrayhunt guide](xrayhunt/) covers offline benchmarks, Chandra image screening, Fermi counterpart ranking, hardness estimates and reproducible CLI and MCP runs. The [original X-ray search plan](PLAN.md) records the first experiments.

<details>
<summary>Run the xrayhunt CLI and MCP server</summary>

From the repository root, use Python 3.10 or newer to search public archives including HEASARC, VizieR, SIMBAD, and Gaia.

```bash
pip install -e '.[mcp]'
xrayhunt catalogs
xrayhunt cone 4xmm 83.633 22.014 --radius 60
xrayhunt known 83.633 22.014 --err 1
xrayhunt hunt fermi-unassoc --limit 25
claude mcp add xrayhunt -- xrayhunt-mcp
```

Review `xrayhunt_runs/query_log.jsonl` for the query history. Failed lookups appear as errors so they can be distinguished from searches with zero matches.

</details>
