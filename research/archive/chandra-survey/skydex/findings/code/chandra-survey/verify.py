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

for r in rows("xsummary", part="all"):
    events = rows("events", name=r["name"])
    for key in ("on", "off", "after_edge"):
        assert sum(int(e[key]) for e in events) == int(r[key])
    assert round(int(r["off"])*4/119, 2) == float(r["expected"])
    for half, sample in [("early", events[:len(events)//2]), ("late", events[len(events)//2:])]:
        assert sum(int(e["on"]) for e in sample) == values("xsummary", "on", name=r["name"], part=half)[0]
    print(r["name"], "on, expected, after edge", r["on"], r["expected"], r["after_edge"])

assert sum(values("fields", "peaks")) == 848
assert sum(values("visits", "count", id="F02-003")) == 77
assert len(rows("cleaned")) == 10 and sum(values("cleaned", "on")) == 76
assert round(sum(values("cleaned", "off")) * 4/189, 2) == 1.86
old = {r["obsid"]: int(r["count"]) for r in rows("visits", id="F15-031")}
new = {r["obs"]: int(r["on"]) for r in rows("events", name="F15-031")}
assert old.keys() == new.keys() and sum(old.values()) == 31 and sum(new.values()) == 32
assert {k: new[k]-old[k] for k in old if new[k]!=old[k]} == {"28303": -1, "28672": 2}
assert values("xsummary", "after_edge", part="all") == [32, 29]
