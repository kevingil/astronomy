"""Reconcile the fixed assessment cohort with reports and per-position catalog logs."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
ROOT = RESEARCH.parent
ALIASES = {
    "ACT 192": "ACT J0414 trials 191 and 192",
    "ACT 4": "ACT J0414 wide trial 4",
    "SPT 226": "SPT northeast 224, 223 and 226",
    "SPT 379": "SPT northeast single feature 379",
    "SPT 242": "SPT northeast western peak 242",
    "SPT 84": "SPT northeast 84",
    "SPT 89": "SPT northeast joint peak 89",
    "SPT 95": "SPT J0411 northeast carbon 95",
    "E0489": "E0489–5100",
    "E0525 B": "E0525–5274 (B)",
    "COSMOS 676074 outskirts": "COSMOS-Web 676074 outskirts",
    "REBELS north": "REBELS field north peak",
    "DESI pair 2 1": "DESI pair 2",
    "DESI pair 2 2": "DESI pair 2",
}
GROUPS = {
    "SPT A": "SPT inner pair", "SPT B": "SPT inner pair",
    "SPT 318": "7025", "SPT 186": "7025",
    "SPT northeast 14 and 236": "plume",
    "SPT J0411 northeast southern plume": "plume",
}


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def reports():
    queued = {}
    ids = set()
    for r in read(ROOT / "findings/queue.csv"):
        path = ROOT / r["report"]
        if (path.stem != r["id"] or r["id"] in ids or r["status"] != "queued"
                or hashlib.sha256(path.read_bytes()).hexdigest() != r["sha256"]):
            raise ValueError(f"Recheck report and update queue: {path}")
        ids.add(r["id"])
        for n in r["positions"].split("|"):
            if n in queued:
                raise ValueError(f"Double submission: {n}")
            queued[n] = r
    return queued


def catalog(filename, service, positions):
    results = {}
    for r in read(HERE / filename):
        name = r["name"]
        if (r["service"] != service or positions[name] != (r["ra"], r["dec"])
                or r["status"] not in {"match", "empty", "unavailable"}):
            raise ValueError(f"Invalid {service} record for {name}")
        if r["status"] == "unavailable":
            if not r["error"] or r["rows"]:
                raise ValueError(f"Failed query lacks error or includes data: {name}")
            results.setdefault(name, ("unavailable", "", ""))
            continue
        hits = json.loads(r["rows"])
        if bool(hits) != (r["status"] == "match") or len(r["sha256"]) != 64:
            raise ValueError(f"Invalid {service} result for {name}")
        results[name] = (r["status"], len(hits), min((h[0] for h in hits), default=""))
    if set(results) != set(positions):
        raise ValueError(f"Missing {service} checks: {positions.keys()-results.keys()}")
    return results


def esa(cohort):
    """Reproduce the positional cut on the independent Gaia archive result."""
    import math

    def vector(a, b):
        x, y = math.radians(float(a)), math.radians(float(b))
        return math.cos(x)*math.cos(y), math.sin(x)*math.cos(y), math.sin(y)

    results = {}
    for record in read(HERE / "gaia-esa.csv"):
        table = list(csv.reader(record["hits"].split("|")))
        if record["status"] != "ok" or table[0] != ["source_id", "ra", "dec"] or len(table) > 800:
            raise ValueError("Check ESA query")
        for t in cohort[int(record["start"])-1:int(record["end"])]:
            origin = vector(t["ra"], t["dec"])
            hits = []
            for source, a, b in table[1:]:
                sep = math.degrees(2*math.asin(math.dist(origin, vector(a,b))/2))*3600
                if sep <= 10:
                    hits.append((round(sep, 4), source))
            results[t["name"]] = sorted(hits)
    return results


def xray_checks(names):
    tables = ("mv_chandra_csc211_fdw", "mv_xsa_epic_source_cat_fdw",
              "mv_cat2sxps_sources_fdw", "mv_erass1_main_fdw")
    by_target = {n: {} for n in names}
    for r in read(HERE / "xray.csv"):
        if r["catalog"] not in tables:
            continue
        if r["status"] in ("match", "empty"):
            hits = json.loads(r["rows"])
            if bool(hits) != (r["status"] == "match") or len(r["sha256"]) != 64:
                raise ValueError("Invalid X-ray response")
            by_target[r["name"]][r["catalog"]] = r["status"]
    if any(set(v) != set(tables) for v in by_target.values()):
        raise ValueError("Incomplete X-ray refresh")
    return by_target


def build():
    cohort = read(RESEARCH / "confirmation.csv")
    pos = {r["name"]: (r["ra"], r["dec"]) for r in cohort}
    queue = reports()
    if len(cohort) != 54 or len(pos) != 54 or not queue.keys() <= pos.keys():
        raise ValueError("Unexpected cohort or unknown queue member")
    sim = catalog("simbad.csv", "SIMBAD", pos)
    viz = catalog("vizier.csv", "VizieR-GaiaDR3", pos)
    cases = {r["id"]: r for r in read(RESEARCH / "cases.csv")}
    flags = Counter(r["position"] for r in read(RESEARCH / "skydex-overlaps.csv"))
    gaia = esa(cohort)
    xray = xray_checks([n for n in pos if cases.get(n, {}).get("track") == "X-ray"])
    for item in cohort:
        n = item["name"]
        key = ALIASES.get(n, n)
        report = queue.get(n)
        if n in {"ACT 200", "SPT A", "SPT B", "J0454 SW"}:
            folder, check = {
                "ACT 200": ("act0414-200", "Check earlier spectroscopy and spatial continuity with the neighboring gas."),
                "SPT A": ("spt0411-inner", "Obtain a lens prediction independent of the A/B gas fits."),
                "SPT B": ("spt0411-inner", "Obtain a lens prediction independent of the A/B gas fits."),
                "J0454 SW": ("j0454-sw", "Repeat at another detector orientation with full H-alpha coverage."),
            }[n]
            reason = item["form"]
            evidence = f"research/{folder}/README.md"
            stage = "Hold"
        elif n in ("SPT 318", "SPT 186"):
            stage = "Hold"
            reason = "No secure companion transition at either 7025 Å peak. Association unknown."
            check = "Test both positions in independent spectra for a second transition."
            evidence = "research/confirmation.md"
        else:
            case = cases[key]
            stage, reason, check = (case[f] for f in ("status", "decision", "next_test"))
            evidence = "research/cases.csv"
        row = dict(name=n, ra=item["ra"], dec=item["dec"],
                   disposition="queued" if report else "research",
                   report_id=report["id"] if report else "", stage=stage,
                   group=GROUPS.get(n, key),
                   reason=reason, next_test=check, evidence=evidence,
                   case_id=key if evidence.endswith(".csv") else "")
        for field in ("novelty", "form", "basis", "redshift", "luminosity_distance_Gpc",
                      "lookback_Gyr", "NED_within_1arcsec", "NED_nearest_arcsec"):
            row[field] = item[field]
        for prefix, data in [("SIMBAD", sim), ("VizieR_GaiaDR3", viz)]:
            row.update(zip([prefix, prefix+"_count", prefix+"_nearest_arcsec"], data[n]))
        row["ESA_GaiaDR3_count"] = len(gaia[n])
        row["ESA_GaiaDR3_nearest_arcsec"] = gaia[n][0][0] if gaia[n] else ""
        row["Xray_18arcsec"] = " | ".join(f"{k}={v}" for k,v in xray.get(n, {}).items())
        row["skydex_proximity_flags"] = flags[n]
        yield row


if __name__ == "__main__":
    rows = list(build())
    with (HERE / "ledger.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for field in ("disposition", "stage", "SIMBAD", "VizieR_GaiaDR3"):
        print(field, Counter(r[field] for r in rows))
