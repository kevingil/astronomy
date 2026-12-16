# Astro

An index of our astronomy research. Each project brings together the observations, analysis, and open questions in one folder.

## Investigations

| Image | Title | Description | Folder |
| --- | --- | --- | --- |
| [<img src="findings/chandra-j232121-115415/images/events.png" width="240" alt="Two Chandra event maps and the CFHT optical image">](findings/chandra-j232121-115415/) | **J232121.35+115414.9** | Eight Chandra observations point to a faint optical source in older CFHT images. We reported the candidate association to [Skydex](https://github.com/macrogrants/skydex/pull/1825). Its nature and distance remain unknown. | [Read investigation](findings/chandra-j232121-115415/) |

For each new project, create `findings/<project-name>/` and add a row above. Write the report in the folder’s `README.md`, put figures in `images/`, and keep analysis code and supporting measurements in `analysis/` and `data/`. Link any public submission from the report.

## Research tools

[Search plan](PLAN.md) · [X-ray search workflow](skills/xray-swarm/SKILL.md) · [Candidate review](skills/xray-vet/SKILL.md)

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
