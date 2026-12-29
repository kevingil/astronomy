"""Check the published tables and display files without a data download."""

import csv
import statistics
from pathlib import Path

here = Path(__file__).resolve().parent


def table(key, length):
    with (here / (key + ".csv")).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == length, (key, len(rows))
    assert all(None not in r and None not in r.values() for r in rows)
    return rows


def indexed(key, n):
    return {r["model"]: r for r in table(key, n)}


def main():
    fit = indexed("models", 12)
    assert set(fit) == set(indexed("brightness", 12))
    g = indexed("geometry", 8)
    assert (
        int(g["extended"]["roots_for_B"]) == 1
        and int(g["strongmass"]["roots_for_B"]) >= 2
    )
    assert float(g["extended"]["offset_arcsec"]) < min(
        float(g["extended"][i + "_res_width"]) for i in "AB"
    )
    assert len(table("hydrogen", 4)) == 4
    assert [float(r["contrast"]) > 2.5 for r in table("bridge", 3)] == [True] * 3
    assert all(abs(float(r["v0"]) - float(r["v1"])) <= 15 for r in table("path", 13))
    mult = table("multiple", 16)
    for r in mult:
        assert int(r["counterpart"]) <= int(r["total"])
    rows = table("opposite", 144)
    for r in rows:
        assert int(r["predicted"]) <= int(r["covered"]) <= int(r["bright"])
    base = [r for r in rows if r["model"] == "extended"][:2]
    assert [(r["predicted"], r["bright"]) for r in base] == [
        ("87", "233"),
        ("261", "261"),
    ]
    controls = table("controls", 96)
    for family in ["lens", "clumpy_two"]:
        cc = [
            float(r["correlation"])
            for r in controls
            if r["model"] == "extended" and r["input"] == family
        ]
        assert len(cc) == 12 and statistics.median(cc) > float(
            base[0]["source_correlation"]
        )
    k = indexed("kinematic", 15)
    assert (
        abs(
            float(k["clumpy_two"]["test_spec_rms"])
            / float(k["strongmass"]["test_spec_rms"])
            - 1
        )
        < 0.01
    )
    positions = table("anchors", 16)
    for key, flag in [("extended", "0"), ("strongmass", "1")]:
        assert [t["B_has_A"] for t in positions if t["model"] == key] == [flag, flag]
    trans = table("transfer", 200)
    for side in "AB":
        subset = [t for t in trans if t["model"] == "extended" and t["source"] == side]
        sky = next(float(t["profile_rms"]) for t in subset if t["input"] == "sky")
        assert sky < statistics.median(
            float(t["profile_rms"]) for t in subset if t["input"] == "clumpy_two"
        )
    nights = table("nights", 90)
    assert {r["model"] for r in nights} == set(k)
    for name in ("extended", "strongmass", "outer", "tied", "velocity"):
        assert (here / (name + ".png")).read_bytes().startswith(b"\x89PNG\r\n")
    print("SPT J0411 follow-up checks passed.")


if __name__ == "__main__":
    main()
