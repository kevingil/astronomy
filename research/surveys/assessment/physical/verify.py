"""Check retained result tables without the image cache."""

import csv
from pathlib import Path
from math import isfinite
from collections import Counter
from statistics import median


def rows(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def check():
    center = [r for r in rows("transfer") if int(r["sample"]) == 0]
    assert len(center) == 5 and sum(int(r["images"]) for r in center) == 3
    assert [round(float(t["miss"]), 2) for t in center if t["miss"]] == [
        0.81,
        0.51,
        0.64,
    ]
    rot = rows("rotation")
    assert len(rot) == 14 * 24
    for scale, expected in [("1.55", 23), ("1.75", 8), ("2.05", 16), ("2.35", 23)]:
        hits = Counter(
            int(t["rotation"]) for t in rot if t["mass"] == scale and t["match"] == "1"
        )
        assert sum(hits[i] >= hits[0] for i in range(15, 360, 15)) == expected
    mock = rows("mock")
    assert len(mock) == 10 and sum(int(r["draws"]) for r in mock) == 1000
    best = max(
        (r for r in mock if r["model"] == "two_flows"),
        key=lambda r: float(r["observed"]),
    )
    assert best["bcg"] == "1.75" and best["at_least_observed"] == "60"
    assert len(rows("reconstruction")) == 25
    cal = [r for r in rows("resolution") if r["sky_A"] == "6300.3"]
    assert len(cal) == 8 and all(
        0 < float(r["corrected_var_a"]) < float(r["corrected_var_b"]) for r in cal
    )
    assert all(
        float(t["edge0"]) < 7000 for t in rows("slit_range") if t["kind"] == "OBJECT"
    )
    assert sum(t["kind"] == "OBJECT" for t in rows("slit_range")) == 4
    assert len(rows("frequency")) == 18 and len(rows("fields")) == 3
    pos = [
        t
        for t in rows("photometry")
        if t["band"] in ["VIS", "Y", "J", "H"] and t["size"] == "0"
    ]
    assert len(pos) == 8 and all(0.60 < float(t["peak_offset"]) < 0.62 for t in pos)
    assert len(rows("recovery")) == 864 and len(rows("injections")) == 96
    assert len(rows("stellar")) == 40
    for t in rows("stellar"):
        assert all(
            isfinite(float(t[k])) for k in ("blue", "red", "red_masked", "CaH", "CaK")
        )
    assert len(rows("templates")) == 14
    for z in ("0.1898", "0.71085"):
        s = [r for r in rows("sed") if r["z"] == z]
        assert len(s) == 8 and max(float(t["rss"]) for t in s) < 2.1
    imgs = rows("act_limits")
    assert len(imgs) == 74 and sum(t["products"] == "5" for t in imgs) == 60
    assert all(min(float(r["O3_early"]), float(r["O3_late"])) < 1 for r in imgs)
    assert sum(int(r["O3_would_detect"]) for r in imgs) == 61
    assert (
        sum(int(r["O3_would_detect"]) * int(r["weak_would_detect"]) for r in imgs) == 34
    )
    print("SPT and ACT physical checks passed.")


if __name__ == "__main__":
    check()
