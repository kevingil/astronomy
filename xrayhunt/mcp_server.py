"""MCP server exposing the same tools as the CLI (stdio transport).
Register in Claude Code:  claude mcp add xrayhunt -- xrayhunt-mcp"""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from . import controls, evidence, tap, xmatch
from .registry import CATALOGS, get

mcp = FastMCP("xrayhunt")


def _tab(t, n=200):
    return [dict(zip(t.colnames, [str(v) for v in row])) for row in t[:n]]


@mcp.tool()
def list_catalogs() -> dict:
    """Registered X-ray, gamma-ray and known-object catalogs with their TAP service and table."""
    return {
        k: {"service": v.service, "table": v.table, "band": v.band, "note": v.note}
        for k, v in CATALOGS.items()
    }


@mcp.tool()
def catalog_columns(catalog: str) -> list[dict]:
    """Column names, units and descriptions for a registered catalog."""
    return _tab(tap.columns(get(catalog)), 1000)


@mcp.tool()
def cone_search(
    catalog: str, ra: float, dec: float, radius_arcsec: float = 30.0, max_rows: int = 100
) -> dict:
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
def hunt_fermi_unassociated(
    limit: int = 25,
    min_abs_b: float = 10.0,
    max_semimajor_deg: float = 0.08,
    catalogs: str = "4xmm,csc,2sxps,erass1",
    outdir: str = "xrayhunt_runs/fermi_unassoc",
    offset: int = 0,
    seed: int = 0,
    replay_tap: str | None = None,
) -> dict:
    """Pulsar-candidate strategy: X-ray sources inside 95% ellipses of steady, curved, unassociated 4FGL sources,
    with annulus chance control and known-object vetting. Writes targets/xsearch/candidates files to outdir."""
    from .strategies import fermi_unassoc as s

    return s.run_all(
        outdir=outdir,
        limit=limit,
        offset=offset,
        seed=seed,
        replay_tap=replay_tap,
        catalogs=catalogs.split(","),
        min_abs_b=min_abs_b,
        max_semimajor_deg=max_semimajor_deg,
    )


@mcp.tool()
def hunt_chandra_recurrent_agn(
    outdir: str,
    manifest: str | None = None,
    images: str | None = None,
    limit: int | None = None,
    offset: int = 0,
    since: str | None = None,
    until: str | None = None,
    download: bool = False,
    catalog_check: bool = False,
    spectra: str | None = None,
    seed: int = 0,
    replay_tap: str | None = None,
) -> dict:
    """Screen ACIS images for repeated peaks. Use manifest and images for offline work.
    Download and catalog checks require explicit opt-in. Repetition alone cannot establish AGN identity."""
    from .strategies import chandra_recurrent_agn as chandra

    return chandra.run_all(
        outdir=outdir,
        manifest=manifest,
        images=images,
        limit=limit,
        offset=offset,
        since=since,
        until=until,
        download=download,
        catalog_check=catalog_check,
        spectra=spectra,
        seed=seed,
        replay_tap=replay_tap,
    )


@mcp.tool()
def verify_run(directory: str) -> dict:
    """Check the SHA-256 inventory of a local xrayhunt run."""
    return evidence.verify(directory)


@mcp.tool()
def stellar_comparison(z: float, mass: float, sfr: float, luminosity: float) -> dict:
    """Compare rest-frame 2–10 keV erg/s with stellar emission given z, solar masses and solar masses/year."""
    return controls.stellar_comparison(z, mass, sfr, luminosity)


@mcp.tool()
def hardness(soft: int, hard: int, off_soft: int, off_hard: int, alpha: float) -> dict:
    """Background-subtracted count hardness using matched bands and effective source/background area ratio."""
    return controls.hardness(soft, hard, off_soft, off_hard, alpha)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
