"""Known-object checks. Each returns (rows, status) where status is 'ok' or an
error string, so callers can keep failures apart from genuine non-matches."""

from __future__ import annotations

from astropy.table import Table

from . import tap
from .registry import SIMBAD_FALLBACK, SIMBAD_TAP, get


def _safe(fn, *a, **k):
    try:
        return fn(*a, **k), "ok"
    except tap.LookupFailed as e:
        return Table(), f"error: {e}"


def simbad(ra, dec, radius_arcsec):
    q = (
        "SELECT main_id, ra, dec, otype, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {ra:.6f}, {dec:.6f}))*3600 AS sep_arcsec "
        "FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec / 3600:.6f})) ORDER BY sep_arcsec"
    )
    rows, status = _safe(tap.run, SIMBAD_TAP, q)
    if status == "ok":
        return rows, status
    other, fallback = _safe(tap.run, SIMBAD_FALLBACK, q)
    if fallback == "ok":
        return other, fallback
    return other, f"{status} (CfA), {fallback} (IDIA)"


def gaia(ra, dec, radius_arcsec):
    return _safe(tap.cone, get("gaia"), ra, dec, radius_arcsec)


def pulsars(ra, dec, radius_arcsec):
    return _safe(tap.cone, get("psrcat"), ra, dec, radius_arcsec)


def known_check(ra, dec, poserr_arcsec):
    """Standard bundle used by vetting agents. Radius = max(3*err, 3")."""
    r = max(3 * poserr_arcsec, 3.0)
    out = {}
    for label, fn, rad in [("simbad", simbad, r), ("gaia", gaia, r), ("psrcat", pulsars, 60.0)]:
        rows, status = fn(ra, dec, rad)
        out[label] = {
            "radius_arcsec": rad,
            "status": status,
            "n": len(rows) if status == "ok" else None,
            "rows_omitted": max(0, len(rows) - 10),
            "rows": [dict(zip(rows.colnames, [str(v) for v in row])) for row in rows[:10]],
        }
    return out
