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

z = values("native", "z", line="OIII")
assert len(z) == 2 and round(mean(z), 4) == 6.5211
assert [round(v, 3) for v in values("gas", "west")] == [1.702, 1.710]
assert len({r["visit"][:5] for r in rows("visits")}) == 2
assert max(values("carbon", "score")) < 1.4
print("Mean redshift, absolute difference", mean(z), abs(z[0]-z[1]))
