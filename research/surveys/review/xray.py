"""Refresh ESA Sky point-source checks for the X-ray subset only."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "skills/finding-review/scripts"))
from catalogs import distance

URL = "https://sky.esa.int/esasky-tap/tap/sync"
TABLES = {
    "mv_chandra_csc211_fdw": ("name", "ra", "dec"),
    "mv_erass1_main_fdw": ('"IAUNAME"', '"RA"', '"DEC"'),
    "mv_cat2sxps_sources_fdw": ('"IAUName"', '"RA"', '"Decl"'),
    "mv_xsa_epic_source_cat_fdw": ("iauname", "ra", "dec"),
}


def fetch(table, targets):
    ident, ra, dec = TABLES[table]
    regions = [f"1=CONTAINS(POINT('ICRS',{ra},{dec}),CIRCLE('ICRS',{t['ra']},{t['dec']},0.005))"
               for t in targets]
    q = f"SELECT TOP 500 {ident} AS src,{ra} AS lon,{dec} AS lat FROM catalogues.{table} WHERE " + " OR ".join(regions)
    when = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sha = ""
    try:
        r = requests.get(URL, params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q), timeout=55)
        sha = hashlib.sha256(r.content).hexdigest()
        r.raise_for_status()
        rows = list(csv.reader(io.StringIO(r.content.decode("utf-8-sig")), strict=True))
        if not rows or [c.lower() for c in rows[0]] != ["src", "lon", "lat"] or len(rows) > 500:
            raise ValueError("invalid TAP response or limit reached")
        hits = {t["name"]: [] for t in targets}
        for name, a, b in rows[1:]:
            found = False
            for t in targets:
                d = distance(*map(float, [t["ra"], t["dec"], a, b]))
                if d <= 18.001:
                    hits[t["name"]].append([round(d, 4), name.strip()])
                    found = True
            if not found:
                raise ValueError("unexpected position")
        return [[t["name"], table, when, sha, "match" if h else "empty", json.dumps(sorted(h)), ""]
                for t in targets for h in [hits[t["name"]]]]
    except (ValueError, requests.RequestException, csv.Error) as e:
        return [[t["name"], table, when, sha, "unavailable", "", str(e)[:55]] for t in targets]


if __name__ == "__main__":
    with (HERE.parent / "cases.csv").open() as f:
        names = {t["id"] for t in csv.DictReader(f) if t["track"] == "X-ray"}
    with (HERE.parent / "confirmation.csv").open() as f:
        targets = [t for t in csv.DictReader(f) if t["name"] in names]
    path = HERE / "xray.csv"
    seen = set()
    if path.exists():
        with path.open() as f:
            seen = {(r["name"], r["catalog"]) for r in csv.DictReader(f) if r["status"] != "unavailable"}
    with path.open("a") as f:
        w = csv.writer(f, lineterminator="\n")
        if not f.tell():
            w.writerow(["name", "catalog", "utc", "sha256", "status", "rows", "error"])
        for table in TABLES:
            todo = [t for t in targets if (t["name"], table) not in seen]
            for offset in range(0, len(todo), 9):
                results = fetch(table, todo[offset:offset+9])
                print(table, len(todo), results[0][4:], flush=True)
                w.writerows(results)
                f.flush()
