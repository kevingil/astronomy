"""Lease a single research follow-up on a shared local checkout. Python 3.10+."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import secrets
import sqlite3
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def groups(ledger):
    jobs = defaultdict(list)
    seen = set()
    with ledger.open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["name"]
            if not name or name in seen or row["disposition"] not in ("research", "queued"):
                raise ValueError(f"invalid or duplicate position: {name}")
            seen.add(name)
            if row["disposition"] == "research":
                if not all(row[k] for k in ("group", "next_test", "evidence", "stage")):
                    raise ValueError(f"missing work instructions: {name}")
                jobs[row["group"]].append(row)
    for group, rows in jobs.items():
        key = digest(json.dumps(sorted(rows, key=lambda r: r["name"]), sort_keys=True).encode())
        yield group, key, rows


def process(db, args):
    db.execute("BEGIN IMMEDIATE")
    db.execute("""CREATE TABLE IF NOT EXISTS jobs (
        key TEXT PRIMARY KEY, owner TEXT, token TEXT, expires INTEGER,
        state TEXT, evidence TEXT, sha256 TEXT)""")
    now = int(time.time())
    counts = Counter()
    for group, key, rows in groups(args.ledger):
        if args.group and group != args.group:
            continue
        job = db.execute("SELECT * FROM jobs WHERE key=?", (key,)).fetchone()
        state = job["state"] if job else "pending"
        if state == "leased" and job["expires"] <= now:
            state = "pending"
        if args.action == "finish":
            if job and job["token"] == args.token:
                if state != "leased" or args.worker != job["owner"]:
                    raise ValueError("expired, finished or wrong worker")
                data = args.evidence.read_bytes()
                if not data.strip():
                    raise ValueError("empty evidence")
                db.execute("UPDATE jobs SET state=?, evidence=?, sha256=? WHERE key=?",
                           (args.outcome, str(args.evidence), digest(data), key))
                return dict(group=group, outcome=args.outcome, evidence=str(args.evidence), sha256=digest(data))
            continue
        if args.action == "retry" and state == "blocked":
            db.execute("DELETE FROM jobs WHERE key=?", (key,))
            return dict(group=group, state="pending")
        if state == "pending" and not any(r["stage"] == "Reopen" for r in rows) and not args.group:
            state = "deferred"
        counts[state] += 1
        if args.action == "claim" and state == "pending":
            token = secrets.token_hex(16)
            expiry = now + args.seconds
            db.execute("INSERT OR REPLACE INTO jobs VALUES (?,?,?,?,?,?,?)",
                       (key, args.worker, token, expiry, "leased", "", ""))
            fields = ("name", "ra", "dec", "reason", "next_test", "evidence", "case_id")
            return dict(group=group, token=token, expires_utc_unix=expiry,
                        positions=[{k: r[k] for k in fields} for r in rows])
    if args.action in ("finish", "retry") or (args.group and not counts):
        raise ValueError("no matching current job, check group, token and ledger revision")
    return {"research_groups": dict(counts)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["status", "claim", "finish", "retry"])
    p.add_argument("--ledger", type=Path, default=Path("research/surveys/review/ledger.csv"))
    p.add_argument("--state", type=Path, default=Path("xrayhunt_runs/review.sqlite"))
    p.add_argument("--worker")
    p.add_argument("--group")
    p.add_argument("--seconds", type=int, default=1800)
    p.add_argument("--token")
    p.add_argument("--outcome", choices=["evidence", "blocked", "hold"])
    p.add_argument("--evidence", type=Path)
    args = p.parse_args()
    if args.action in ("claim", "finish") and (not args.worker or args.seconds < 1):
        p.error("provide --worker and a positive lease duration")
    if args.action == "finish" and not (args.token and args.evidence and args.outcome):
        p.error("finish needs --token, --outcome and --evidence")
    if args.action == "retry" and not args.group:
        p.error("retry needs a blocked --group")
    args.state.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(args.state, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            result = process(db, args)
        print(json.dumps(result, ensure_ascii=False))
    finally:
        db.close()


if __name__ == "__main__":
    main()
