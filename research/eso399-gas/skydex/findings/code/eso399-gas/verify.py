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

redshifts = []
for line, expected in [("Hα", 0.025840), ("[N II]", 0.025839)]:
    z = values("north-fits", "z", r="0.12", line=line)
    assert len(z) == 5 and round(mean(z), 6) == expected
    redshifts.append(mean(z))
    print(line, mean(z), stdev(z))
dv = 299792.458 * (redshifts[0] - redshifts[1]) / (1+0.0251503)
assert abs(dv) < 1
print("Difference (km/s)", dv)
