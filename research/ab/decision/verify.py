"""Offline verification for the decision and exported model cases."""

import csv
from pathlib import Path

base = Path(__file__).resolve().parent


def read(name, n):
    with (base / name).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == n
    return rows


spec = read("spectra.csv", 8)
assert len({r["obs"] for r in spec}) == 4 and len({r["sha"] for r in spec}) == 8
stars = read("stellar.csv", 32)
assert all(
    295 < float(r["width_kms"]) < 315
    for r in stars
    if r["band"] == "Ca" and not int(r["exclude"])
)
line = read("outer.csv", 9)
assert all(
    min(float(r["first"]), float(r["second"])) > 4
    for r in line
    if r["feature"] == "MgII"
)
mg = read("mg.csv", 5)
both = read("combined.csv", 10)
assert all(r["mass_ok"] == r["gas_ok"] == "1" for r in mg + both)
assert {r["B_in_A"] for r in mg} == {"0", "1"}
assert (
    max(float(r["arc_test"]) for r in mg) - min(float(r["arc_test"]) for r in mg)
    < 0.001
)
assert min(float(r["miss"]) for r in read("locations.csv", 20) if r["miss"]) > 0.45
sky = read("skydex.csv", 2272)
assert all("spt0411-inner" not in r["path"] for r in sky)
cases = read(
    "../../../findings/spt0411-inner/skydex/findings/code/muse-spt0411-inner/lens_cases.csv",
    11,
)
for kind, table in [
    ("magnesium", mg),
    ("joint", [t for t in both if t["mode"] == "both"]),
]:
    assert [(r["bcg"], r["spec"]) for r in cases if r["model"] == kind] == [
        (r["bcg"], r["spec"]) for r in table
    ]
assert abs(min(float(r["spec"]) for r in mg) / float(cases[-1]["spec"]) - 1) < 0.01
print(
    "Spectrum manifests, stellar fits, absorption checks, mass grid, model scores and SkyDex index verified."
)
