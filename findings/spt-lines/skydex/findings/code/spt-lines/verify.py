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

centers = values("free", "center", k="O3")
assert [round(c, 2) for c in centers[:2]] == [7059.42, 7059.32]
for trial, center in [("318", 7025.122), ("186", 7025.219)]:
    assert values("q318-fit", "center", id=trial, group="all", model="single") == [center]
    for split in ("early", "late"):
        test, = rows("q318-field", id=trial, group=split)
        assert int(test["above"]) == 0 and int(test["n"]) == 1502
    companions = values("q318-other", "all", id=trial)
    assert len(companions) == 13 and max(companions) < 5
    print(trial, "center", center, "best companion", max(companions))
