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

for epoch in ("early", "late", "all"):
    fits = rows("lines", group=epoch, method="plane", window="full")
    assert len(fits) == 5 and min(fits, key=lambda r: float(r["rms"]))["model"] == "OII"
pair, = rows("split", tag="all", kind="plane")
assert round(float(pair["red"]) - float(pair["blue"]), 2) == 5.72
assert round(float(pair["formal"]), 2) == 0.57
peak, = rows("late", id="4")
assert [round(float(peak[k]), 2) for k in ("score", "later")] == [4.61, 7.93]
assert [round(x, 2) for x in values("subtracted", "score", id="4", line="O3")] == [3.50, 6.57, 8.09]
print("Separation (A)", pair["split"], "trial 4 map contrasts", peak["score"], peak["later"])
