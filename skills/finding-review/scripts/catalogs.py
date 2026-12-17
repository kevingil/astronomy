"""Validate and checkpoint one circle per position. Use a single writer per log."""
import argparse
import csv
import hashlib
import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests

SIMBAD = ["simbad.idia.ac.za", "simbad.cfa.harvard.edu"]
RADIUS = 10.8


def distance(ra, dec, a, b):
    x, y, u, v = map(math.radians, (ra, dec, a, b))
    s = math.sin((y-v)/2)**2 + math.cos(y)*math.cos(v)*math.sin((x-u)/2)**2
    return math.degrees(2*math.asin(math.sqrt(s))) * 3600


def simbad(target, host):
    a, b = float(target["ra"]), float(target["dec"])
    if not (0 <= a < 360 and -90 <= b <= 90):
        raise ValueError("invalid coordinates")
    query = ("SELECT TOP 100 main_id,ra,dec,rvz_redshift FROM basic WHERE "
             f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.003))")
    return f"https://{host}/simbad/sim-tap/sync", dict(
        REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query)


def parse_simbad(raw, target):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    if reader.fieldnames != ["main_id", "ra", "dec", "rvz_redshift"]:
        raise ValueError("unexpected TAP response")
    matches = []
    for row in reader:
        if None in row or None in row.values() or not row["main_id"]:
            raise ValueError("bad row")
        d = distance(*map(float, [target["ra"], target["dec"], row["ra"], row["dec"]]))
        if not math.isfinite(d) or d > RADIUS + .01:
            raise ValueError("outside requested cone")
        matches.append([round(d, 5), row["main_id"], row["rvz_redshift"]])
    if len(matches) >= 100:
        raise ValueError("possible truncation")
    return sorted(matches)


def query(t, service, hosts, builder, parser):
    attempts = []
    for host in hosts:
        url, params = builder(t, host)
        rec = dict(name=t["name"], ra=t["ra"], dec=t["dec"], service=service,
                   host=host, utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   status="unavailable", sha256="", rows="", error="")
        try:
            r = requests.get(url, params=params, timeout=90 if service.startswith("VizieR") else 18)
            rec["sha256"] = hashlib.sha256(r.content).hexdigest()
            r.raise_for_status()
            hits = parser(r.content, t)
            rec.update(status="match" if hits else "empty",
                       rows=json.dumps(hits, separators=(",", ":")))
        except requests.HTTPError as e:
            rec["error"] = "HTTP " + str(e.response.status_code)
        except requests.RequestException as e:
            rec["error"] = type(e).__name__
        except (ValueError, csv.Error) as e:
            rec["error"] = str(e)[:100]
        attempts.append(rec)
        if rec["status"] != "unavailable":
            break
        time.sleep(.4)
    return attempts


def key(row):
    return row["name"], float(row["ra"]), float(row["dec"])


def run(args, service, hosts, builder, parser):
    path = Path(args.log)
    with open(args.input) as f:
        targets = list(csv.DictReader(f))
    if len({key(t) for t in targets}) != len(targets):
        raise ValueError("duplicate input")
    seen = set()
    if path.exists():
        with path.open() as f:
            seen = {key(r) for r in csv.DictReader(f) if r["service"] == service
                    and r["status"] in ("match", "empty")}
    jobs = [t for t in targets if key(t) not in seen and (not args.only or t["name"] in args.only)]
    print(f"{service}: {len(jobs)} pending", flush=True)
    with path.open("a", newline="") as f, ThreadPoolExecutor(args.workers) as pool:
        for rows in pool.map(lambda t: query(t,service,hosts,builder,parser), jobs):
            w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)
            f.flush()
            print(rows[-1]["name"], rows[-1]["status"], flush=True)


def options():
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("log")
    p.add_argument("--workers", type=int, choices=range(1,5), default=2)
    p.add_argument("--only", action="append")
    return p.parse_args()


if __name__ == "__main__":
    run(options(), "SIMBAD", SIMBAD, simbad, parse_simbad)
