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

old = rows("line_tests", model="anchor")
new = rows("registered_line_tests", model="anchor")
assert len(old) == len(new) == 6 and all(r["passed"] == "False" for r in old)
assert len(rows("alignment", accept="True")) == 22
assert max(values("alignment", "split_error")) < 0.4
for a, b in zip(old, new):
    assert (a["name"], a["anchor"]) == (b["name"], b["anchor"])
    passed = float(b["total"]) > 5 and min(float(b[k]) for k in ("early", "late")) > 2
    assert passed == (b["name"] != "E0525 B")
    print(a["anchor"], a["total"], b["total"], passed)
assert sum(n > 0 for n in values("sky", "controls_ge", wl="5578.28")) == 6
assert values("registered_line_tests", "total", predicted_A="5632.2") == [0.556]
