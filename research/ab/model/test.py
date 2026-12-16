"""Offline consistency test. Uses only recorded CSVs."""

import csv, math, statistics
from pathlib import Path


def read(stem):
    with (Path(__file__).parent / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


g = read("geometry")[1]
t = float(g["t"])
E = float(g["theta_E"])


def source(name):
    x = float(g[name])
    return x * (1 - (E / x) ** t)


assert abs(source("inner_radius") + source("outer_radius")) < 1e-5
assert abs(source("third_radius") + source("outer_radius")) < 1e-5
assert abs(source("radial_critical") + source("outer_cutoff")) < 1e-5
assert float(g["sis_scaled"]) > 5 and float(g["sis_pair"]) < 3.3
assert all(
    float(t["max_within_0p5"]) < 10 for t in read("counter") if t["model"] == "SIS"
)
for row in read("parity"):
    if float(row["aperture"]) <= 1:
        assert float(row["radial"]) > 0
        assert (float(row["tangential"]) < 0) == (row["region"] == "inner")
v = [abs(float(r["residual"])) for r in read("pairing") if r["residual"]]
assert len(v) == 22 and statistics.median(v) == 10
print(
    "Checked radial lens equation, SIS discrepancy, parity signs and velocity sample."
)
