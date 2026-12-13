# xrayhunt

Tools (CLI + MCP server) and swarm skills for agents hunting new or
uncatalogued X-ray objects in public archives (HEASARC, CDS/VizieR, SIMBAD,
Gaia), packaged so results can go to [skydex](https://github.com/macrogrants/skydex).

Not a harness: any agent runtime that can run a shell or an MCP server can use it.

```bash
pip install -e '.[mcp]'
xrayhunt catalogs
xrayhunt cone 4xmm 83.633 22.014 --radius 60
xrayhunt known 83.633 22.014 --err 1
xrayhunt hunt fermi-unassoc --limit 25          # first strategy: pulsar candidates
claude mcp add xrayhunt -- xrayhunt-mcp          # same tools over MCP
```

Skills: `skills/xray-swarm` (coordinator loop), `skills/xray-vet` (skeptic per candidate).
Every query is logged to `xrayhunt_runs/query_log.jsonl`; failed lookups are
recorded as errors, never as "no match".
