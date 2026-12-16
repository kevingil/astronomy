# Astro

An index of our astronomy research. Each project brings together the observations, analysis, and open questions in one folder.

## Investigations

| Image | Title | Description | Folder |
| --- | --- | --- | --- |
| [<img src="findings/chandra-j232121-115415/images/events.png" width="240" alt="Two Chandra event maps and the CFHT optical image">](findings/chandra-j232121-115415/) | **J232121.35+115414.9** | Eight Chandra observations point to a faint optical source in older CFHT images. We reported the candidate association to [Skydex](https://github.com/macrogrants/skydex/pull/1825). Its nature and distance remain unknown. | [Read investigation](findings/chandra-j232121-115415/) |

For each new project, create `findings/<project-name>/` and add a row above. Write the report in the folder’s `README.md`, put figures in `images/`, and keep analysis code and supporting measurements in `analysis/` and `data/`. Link any public submission from the report.

## Skills

| Skill | When to use it | What it does |
| --- | --- | --- |
| [xray-swarm](skills/xray-swarm/SKILL.md) | Starting an X-ray search across many fields | Divides the search into fields, sets selection criteria, and reserves observations for independent checks. Records which candidates passed or failed and why. |
| [xray-vet](skills/xray-vet/SKILL.md) | Evaluating one X-ray candidate | Checks catalogs and prior reports, tests for detector artifacts, and assesses the evidence for variability, pulsations, and possible counterparts. |
| [infrared-vet](skills/infrared-vet/SKILL.md) | Checking for infrared light at a known position | Calibrates images with field stars, measures flux at the target and comparison positions, and tests whether noise or nearby sources could explain the signal. |

The [X-ray visit test](skills/xray-vet/references/low-count.md#reproduce-a-temporal-diagnostic) and [infrared photometry guide](skills/infrared-vet/references/photometry.md) include examples that run offline with Python, NumPy, and SciPy.

## Research tools

The [xrayhunt Python package](xrayhunt/) provides the CLI and MCP server used in the [X-ray search plan](PLAN.md).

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
