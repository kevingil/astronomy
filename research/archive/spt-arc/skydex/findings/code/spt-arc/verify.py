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

z = values("gas", "free_z", line="CIII1907")
assert len(z) == 4 and round(mean(z), 4) == 2.6627
c = values("compare", "contrast", line="CIII", component="gas")
assert [round(x, 2) for x in c] == [4.47, 3.93, 2.84, 7.14]
assert max(values("compare", "contrast", line="CIII", component="bright")) < 0
assert [round(x, 2) for x in values("controls", "contrast", line="OIII", kind="wave")[:2]] == [4.24, 2.57]
print("Carbon mean redshift and sample scatter", mean(z), stdev(z))
