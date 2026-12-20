"""Reconcile SkyDex assessments without mutating the discovery ledger or submission queue."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, strict=True))


def reconcile(ledger, queue, decisions):
    by_name = {r["name"]: r for r in ledger}
    queued = [n for r in queue for n in r["positions"].split("|")]
    if len(by_name) != len(ledger) or len(queued) != len(set(queued)):
        raise ValueError("Repeated position in ledger or queue")
    if set(queued) != {n for n, r in by_name.items() if r["disposition"] == "queued"}:
        raise ValueError("Rebuild the research ledger after queue changes")
    names = {r["name"] for r in decisions}
    # The screen is a fixed cohort. A promotion changes disposition, not membership.
    expected = set(by_name) - {"ACT 200", "SPT A", "SPT B", "J0454 SW"}
    assigned = {n: r["id"] for r in queue for n in r["positions"].split("|")}
    if len(names) != len(decisions) or names != expected:
        raise ValueError(f"Missing, duplicate or out-of-scope assessment: {expected ^ names}")
    for row in decisions:
        if (None in row or row["decision"] not in {"prepare", "hold", "decline"}
                or bool(row["report"]) != (row["decision"] == "prepare")
                or not all(row[k] and row[k].strip() for k in ("claim", "reason", "required_check", "evidence"))
                or not (RESEARCH / row["evidence"]).is_file()):
            raise ValueError(f"Invalid decision or missing evidence for {row['name']}")
        src = by_name[row["name"]]
        report = assigned.get(row["name"], "")
        if report != src["report_id"] or (report and report != row["report"]):
            raise ValueError(f"Unexpected queue assignment for {row['name']}")
        yield {**row, "queued_as": report, **{k: src[k] for k in ("ra", "dec", "case_id", "stage", "novelty", "skydex_proximity_flags")}}


def review():
    return list(reconcile(read(RESEARCH / "surveys/review/ledger.csv"),
                          read(RESEARCH.parent / "findings/queue.csv"), read(HERE / "positions.csv")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", help="print one proposed report group with coordinates and limits")
    args = parser.parse_args()
    rows = review()
    if args.report:
        selected = [r for r in rows if r["report"] and r["report"] == args.report]
        if not selected:
            parser.error("unknown report group")
        print(json.dumps(selected, ensure_ascii=False, indent=2))
    else:
        print(len(rows), "positions", dict(Counter(r["decision"] for r in rows)))
        groups = Counter(r["report"] for r in rows if r["report"])
        print(len(groups), "proposed reports", dict(groups))
        print(len({r["queued_as"] for r in rows if r["queued_as"]}), "queued from this review")
