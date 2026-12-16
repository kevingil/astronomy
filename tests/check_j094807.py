"""Optional recovery test using only the published seven ACIS center images."""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from xrayhunt import evidence
from xrayhunt.geometry import sep_deg
from xrayhunt.strategies.chandra_recurrent_agn import run_all


def check(root):
    base = root / "data/j094807"
    checks = {
        name: digest
        for digest, name in (
            line.split("  ", 1) for line in (root / "data/sha256.txt").read_text().splitlines()
        )
    }
    with (base / "match/input/visits.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["field"] == "57"]
    if len(rows) != 7:
        raise ValueError("Expected the published seven-visit sample")
    with TemporaryDirectory() as d:
        path = Path(d) / "inputs.csv"
        out = Path(d) / "run"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["field", "obs", "file", "sha256"], extrasaction="ignore"
            )
            writer.writeheader()
            for row in rows:
                writer.writerow(dict(row, sha256=checks["j094807/raw/" + row["file"]]))
        result = run_all(out, path, base / "raw")
        evidence.verify(out)
        peaks = json.loads((out / "recurrent.json").read_text())
        matches = [
            p for p in peaks if sep_deg(p["ra"], p["dec"], 147.03314119, -1.28184115) * 3600 < 1
        ]
        if len(matches) != 1 or matches[0]["repeated_visits"] != 4:
            raise ValueError("Failed J094807 recovery")
        print(json.dumps(dict(result, recovered=matches[0]), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path)
    check(parser.parse_args().checkout)
