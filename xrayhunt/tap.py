"""TAP access with the failure discipline skydex asks for: a failed lookup is
recorded as an error, never as 'no match', and every query is logged."""

from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import time
from pathlib import Path

import requests
from astropy.io.votable import parse
from astropy.table import Table
from pyvo.dal.tap import TAPResults

from . import evidence
from .registry import Catalog

LOG = Path("xrayhunt_runs/query_log.jsonl")


class LookupFailed(RuntimeError):
    pass


def _log(rec: dict):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    paths = [LOG]
    if evidence.current.get():
        paths.append(evidence.current.get() / "queries.jsonl")
    for path in paths:
        with path.open("a") as f:
            f.write(json.dumps(rec) + "\n")


def run(service_url: str, adql: str, maxrec: int = 100000, retries: int = 2) -> Table:
    """Keep the original TAP responses, including error and overflow records."""
    for attempt in range(retries + 1):
        start = time.monotonic()
        rec = {
            "utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "service": service_url,
            "adql": adql,
            "maxrec": maxrec,
            "attempt": attempt,
            "ok": False,
        }
        try:
            snapshot = evidence.snapshot.get()
            if snapshot is not None:
                path = snapshot.get((service_url, adql, maxrec))
                if not path:
                    raise LookupFailed("Missing exact query in TAP snapshot")
                payload = path.read_bytes()
                rec["replayed"] = True
            else:
                resp = requests.post(
                    service_url.rstrip("/") + "/sync",
                    timeout=(15, 120),
                    data={
                        "REQUEST": "doQuery",
                        "LANG": "ADQL",
                        "QUERY": adql,
                        "MAXREC": maxrec,
                        "FORMAT": "votable",
                    },
                )
                payload = resp.content
            out = evidence.current.get()
            if out:
                dest = out / "responses"
                dest.mkdir(exist_ok=True)
                path = dest / (hashlib.sha256(payload).hexdigest() + ".xml")
                path.write_bytes(payload)
                rec["file"] = str(path.relative_to(out))
            if snapshot is None:
                resp.raise_for_status()
            res = TAPResults(parse(io.BytesIO(payload)))
            tab = res.to_table()
            rec.update(
                rows=len(tab), truncated=res.status[0].upper() == "OVERFLOW" or len(tab) >= maxrec
            )
            if rec["truncated"]:
                raise LookupFailed(f"Truncated response (maxrec={maxrec}), narrow query")
            rec["ok"] = True
            return tab
        except Exception as exc:
            rec["error"] = repr(exc)[:500]
            if isinstance(exc, LookupFailed) or attempt == retries:
                raise LookupFailed(f"{service_url}: {exc!r}") from exc
        finally:
            rec["secs"] = round(time.monotonic() - start, 2)
            _log(rec)
        time.sleep(2 * (attempt + 1))


def cone(cat: Catalog, ra: float, dec: float, radius_arcsec: float, extra_where: str = "") -> Table:
    cols = ", ".join(
        dict.fromkeys(
            [cat.name, cat.ra, cat.dec] + ([cat.poserr] if cat.poserr else []) + cat.extra
        )
    )
    where = (
        f"1=CONTAINS(POINT('ICRS', {cat.ra}, {cat.dec}), "
        f"CIRCLE('ICRS', {ra:.6f}, {dec:.6f}, {radius_arcsec / 3600.0:.6f}))"
    )
    if extra_where:
        where += f" AND ({extra_where})"
    return run(cat.service, f"SELECT {cols} FROM {cat.table} WHERE {where}")


def columns(cat: Catalog) -> Table:
    t = cat.table.strip('"')
    return run(
        cat.service,
        f"SELECT column_name, unit, description FROM TAP_SCHEMA.columns WHERE table_name = '{t}'",
    )
