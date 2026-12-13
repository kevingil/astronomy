"""MCP server exposing the same tools as the CLI (stdio transport).
Register in Claude Code:  claude mcp add xrayhunt -- xrayhunt-mcp"""
from __future__ import annotations
from mcp.server.fastmcp import FastMCP
from . import tap, xmatch
from .registry import CATALOGS, get

mcp = FastMCP("xrayhunt")


def _tab(t, n=200):
    return [dict(zip(t.colnames, [str(v) for v in row])) for row in t[:n]]


@mcp.tool()
def list_catalogs() -> dict:
    """Registered X-ray, gamma-ray and known-object catalogs with their TAP service and table."""
    return {k: {"service": v.service, "table": v.table, "band": v.band, "note": v.note} for k, v in CATALOGS.items()}


@mcp.tool()
def catalog_columns(catalog: str) -> list[dict]:
    """Column names, units and descriptions for a registered catalog."""
    return _tab(tap.columns(get(catalog)), 1000)


@mcp.tool()
def cone_search(catalog: str, ra: float, dec: float, radius_arcsec: float = 30.0, max_rows: int = 100) -> dict:
    """Sources in a registered catalog within radius of (ra, dec) ICRS degrees. Errors are raised, never returned as empty."""
    t = tap.cone(get(catalog), ra, dec, radius_arcsec)
    return {"n": len(t), "rows": _tab(t, max_rows)}


@mcp.tool()
def run_adql(catalog: str, query: str) -> dict:
    """Run raw ADQL on the TAP service that hosts `catalog` (use for joins, cuts, TAP_SCHEMA)."""
    t = tap.run(get(catalog).service, query)
    return {"n": len(t), "rows": _tab(t)}


@mcp.tool()
def known_object_check(ra: float, dec: float, poserr_arcsec: float = 2.0) -> dict:
    """SIMBAD + Gaia DR3 + ATNF pulsar check. Each source reports status ok/error separately from match count."""
    return xmatch.known_check(ra, dec, poserr_arcsec)


@mcp.tool()
def hunt_fermi_unassociated(limit: int = 25, min_abs_b: float = 10.0, max_semimajor_deg: float = 0.08,
                            catalogs: str = "4xmm,csc,2sxps,erass1", outdir: str = "xrayhunt_runs/fermi_unassoc") -> dict:
    """Pulsar-candidate strategy: X-ray sources inside 95% ellipses of steady, curved, unassociated 4FGL sources,
    with annulus chance control and known-object vetting. Writes targets/xsearch/candidates files to outdir."""
    from .strategies import fermi_unassoc as s
    return s.run_all(outdir=outdir, limit=limit, catalogs=catalogs.split(","),
                     min_abs_b=min_abs_b, max_semimajor_deg=max_semimajor_deg)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
