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

for site, expected in [("grid", 2.24), ("early_centroid", 4.88)]:
    score, = values("bridge", "score", position=site, air="5590.0096", sigma="1.5")
    assert round(score, 2) == expected
    print(site, score)
p, = rows("photometry", radius="0.2", band="F775W", site="NE")
assert round(float(p["nJy"]), 2) == 44.35
assert min(values("combined", "contrast", line="o", id="NE-SW", shift="0")) > 0
