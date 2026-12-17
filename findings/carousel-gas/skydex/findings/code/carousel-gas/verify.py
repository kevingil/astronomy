"""Recalculate the reported diagnostics from the attached derived tables with Python 3."""
import csv
import hashlib
from pathlib import Path
from statistics import mean, median, stdev

BASE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError("Run without optimization to enable checks")


def rows(table, **filters):
    with (BASE / (table + ".csv")).open(encoding="utf-8", newline="") as f:
        selected = [r for r in csv.DictReader(f, strict=True)
                    if all(r[k] == v for k, v in filters.items())]
    assert selected, (table, filters)
    return selected


def values(table, field, **filters):
    return [float(r[field]) for r in rows(table, **filters)]


for entry in rows("manifest"):
    path = BASE / entry["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["sha256"], path.name

for k, expected in [("7488", 0.495621), ("7417", 0.495628), ("7270", 0.495582)]:
    z = values("fits", "z", k=k)
    assert len(z) == 4 and round(mean(z), 6) == expected
    print(k, "mean and sample scatter", mean(z), stdev(z))
scores = values("replication", "score", k="7270", label="peak")
assert [round(s, 2) for s in scores] == [-0.06, -0.22]
