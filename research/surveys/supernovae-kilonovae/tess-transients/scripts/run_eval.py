#!/usr/bin/env python3
"""Run a detector on Dev-Bench (or Lockbox-Bench) and log to experiments.tsv."""

from __future__ import annotations

import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tesshunt.eval import evaluate_detector

LEDGER = ROOT / "experiments.tsv"
COLS = [
    "timestamp_utc",
    "split",
    "detector",
    "version",
    "H_score",
    "rec_kn_faint_far01",
    "rec_sn_faint_far01",
    "pauc_kn_05",
    "pauc_sn_05",
    "m50_kn",
    "m50_sn",
    "real_sn_bright_rec",
    "real_sn_all_rec",
    "ast_rej_far02",
    "flare_rej_far02",
    "inv_far02",
    "ms_per_cube",
    "thresh_far01",
    "thresh_far02",
    "notes",
]


def load_detector(spec: str):
    """Load detector class from 'module:ClassName' under tesshunt.detectors."""
    mod_name, cls_name = spec.split(":")
    mod = importlib.import_module(f"tesshunt.detectors.{mod_name}")
    cls = getattr(mod, cls_name)
    return cls()


def append_ledger(summary: dict, notes: str = "") -> None:
    write_hdr = not LEDGER.exists()
    row = dict(summary)
    row["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    row["notes"] = notes.replace("\t", " ").replace("\n", " ")
    with LEDGER.open("a") as f:
        if write_hdr:
            f.write("\t".join(COLS) + "\n")
        f.write("\t".join(str(row.get(c, "")) for c in COLS) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("detector", help="e.g. v0_baseline:BaselineV0Detector")
    p.add_argument("--split", choices=["dev", "lockbox"], default="dev")
    p.add_argument("--notes", default="")
    p.add_argument("--no-log", action="store_true")
    args = p.parse_args()

    det = load_detector(args.detector)
    out = evaluate_detector(det, split=args.split, verbose=True)
    if not args.no_log:
        append_ledger(out["summary"], notes=args.notes)
        print(f"Logged to {LEDGER}")


if __name__ == "__main__":
    main()
