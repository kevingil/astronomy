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

from math import hypot, cos, radians

for p, target in zip(rows("positions"), [14.0, 6.8, 4.5]):
    ra, dec = float(p["ra"]), float(p["dec"])
    nearest = min(hypot((float(r["ra"])-ra)*cos(radians(dec)), float(r["dec"])-dec)
                  for r in rows("coverage")) * 3600
    assert abs(nearest-target) < 0.1
    print(p["name"], "nearest SPT-GMOS (arcsec)", nearest)
z = values("ne-knots", "z", trial="226", line="O3")
assert len(z) == 4 and abs(median(z)-0.40974) < 0.00005
for trial, expected in [("17", 0.32047), ("84", 0.41259)]:
    v = values("line-fits", "z", id=trial, line="OIII")
    assert len(v) == 4 and abs(mean(v)-expected) < 0.00005
    print(trial, "oxygen redshift", mean(v), "scatter", stdev(v))
for split in ("early", "later"):
    for line in {r["line"] for r in rows("exchange")}:
        group = rows("exchange", stage=split, line=line)
        assert max(float(r["fg_sse"]) for r in group) < min(float(r["bg_sse"]) for r in group)
