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

for group in ("first", "later"):
    v = values("profiles", "velocity", line="O2", group=group)
    assert len(v) == 5 and all(a > b for a, b in zip(v, v[1:]))
    assert 170 < v[0] - v[-1] < 220
    print(group, "velocity change (km/s)", v[-1]-v[0])
    for line in ("O2", "Hb"):
        assert values("masked", "rank", group=group, line=line) == [1]*4
