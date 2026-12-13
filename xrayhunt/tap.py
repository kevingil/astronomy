"""TAP access with the failure discipline skydex asks for: a failed lookup is
recorded as an error, never as 'no match', and every query is logged."""
from __future__ import annotations
import datetime as dt, json, time
from pathlib import Path
import pyvo
from astropy.table import Table

from .registry import Catalog

LOG = Path("xrayhunt_runs/query_log.jsonl")


class LookupFailed(RuntimeError):
    pass


def _log(rec: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def run(service_url: str, adql: str, maxrec: int = 100000, retries: int = 2) -> Table:
    last = None
    for attempt in range(retries + 1):
        t0 = time.time()
        try:
            svc = pyvo.dal.TAPService(service_url)
            res = svc.run_sync(adql, maxrec=maxrec)
            tab = res.to_table()
            truncated = len(tab) >= maxrec
            _log({"utc": dt.datetime.utcnow().isoformat(), "service": service_url, "adql": adql,
                  "rows": len(tab), "truncated": truncated, "secs": round(time.time() - t0, 2), "ok": True})
            if truncated:
                raise LookupFailed(f"result hit maxrec={maxrec}; query is truncated, narrow it")
            return tab
        except LookupFailed:
            raise
        except Exception as e:  # network / service errors
            last = e
            _log({"utc": dt.datetime.utcnow().isoformat(), "service": service_url, "adql": adql,
                  "ok": False, "error": repr(e)[:500], "attempt": attempt})
            time.sleep(2 * (attempt + 1))
    raise LookupFailed(f"{service_url}: {last!r}")


def cone(cat: Catalog, ra: float, dec: float, radius_arcsec: float, extra_where: str = "") -> Table:
    cols = ", ".join(dict.fromkeys([cat.name, cat.ra, cat.dec] + ([cat.poserr] if cat.poserr else []) + cat.extra))
    where = (f"1=CONTAINS(POINT('ICRS', {cat.ra}, {cat.dec}), "
             f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec/3600.0:.6f}))")
    if extra_where:
        where += f" AND ({extra_where})"
    return run(cat.service, f"SELECT {cols} FROM {cat.table} WHERE {where}")


def columns(cat: Catalog) -> Table:
    t = cat.table.strip('"')
    return run(cat.service, f"SELECT column_name, unit, description FROM TAP_SCHEMA.columns WHERE table_name = '{t}'")
