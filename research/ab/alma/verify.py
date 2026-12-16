"""Offline checks of archived tables and controls. Pass --cache to verify FITS pixels."""

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def table(stem):
    with (ROOT / (stem + ".csv")).open() as f:
        return list(csv.DictReader(f))


def extremes(stem):
    scores = [float(x["score"]) for x in table(stem)]
    return max(scores), min(scores)


def check():
    obs = table("alma")
    assert len(obs) == 8 and len({t["member_ous_uid"] for t in obs}) == 2
    assert len({t["obs_id"] for t in obs}) == 8
    for stem, n in [
        ("mfs", 8),
        ("primary", 4),
        ("cubes", 8),
        ("priors", 6),
        ("candidate", 4),
        ("repeat", 2),
    ]:
        rows = table(stem)
        assert len(rows) == n == len({r["name"] for r in rows})
        for row in rows:
            assert not row["error"] and len(row["sha"]) == 64 and int(row["bytes"]) > 0
            if "--cache" in sys.argv:
                from astropy.io import fits

                from discover import cache

                file = cache / (
                    row["name"]
                    + ("-mfs.fits" if stem in ("mfs", "primary") else ".fits")
                )
                if row.get("data_sha"):
                    assert (
                        hashlib.sha256(
                            fits.getdata(file).squeeze().tobytes()
                        ).hexdigest()
                        == row["data_sha"]
                    )
                else:
                    assert hashlib.sha256(file.read_bytes()).hexdigest() == row["sha"]
    assert all(
        float(t["at_peak"]) > 0.8 and float(t["min_at_23"]) > 0.6
        for t in table("gains")
    )
    assert len(table("cubes-controls")) == 24
    assert all(
        int(t["flagged"]) == (3 if t["name"] == "UDS28473-25" else 0)
        and int(t["searched"])
        == int(t["nchan"]) - int(t["flagged"]) - 8 * float(t["sigma"])
        for t in table("cubes-controls")
    )
    assert all(
        abs(v) < 6 for stem in ("cubes-peaks", "priors-peaks") for v in extremes(stem)
    )
    candidates = [t for t in table("broad") if float(t["score"]) >= 6]
    assert len(candidates) == 2 and all(
        t["field"] == "UDS16442" and float(t["weakest_omit"]) > 5 for t in candidates
    )
    assert extremes("broad")[1] > -5
    for level, n in [("8", 22), ("4", 2)]:
        vals = [
            int(t["recovered"]) for t in table("injections") if t["nominal"] == level
        ]
        assert len(vals) == 24 and sum(vals) == n
    intervals = sorted(
        set(
            (float(t["t_min"]), float(t["t_max"]))
            for t in obs + table("repeat-obs")
            if t["target_name"] != "UDS28473"
        )
    )
    assert len(intervals) == 3 and all(
        a[1] < b[0] for a, b in zip(intervals, intervals[1:])
    )
    x = table("comparison")
    assert len(x) == 3
    for row in x:
        freq = float(row["mean_freq_GHz"])
        assert abs(345.79599 / freq - 1 - float(row["z_if_CO32"])) < 1e-6
        assert abs(float(row["z_if_CO32"]) - 2.223) < 0.001
        assert float(row["low_east"]) - float(row["high_east"]) > 0.15
    assert (
        float(x[0]["east_fixed"]) > 6 and max(float(r["east_fixed"]) for r in x[1:]) < 3
    )
    print(
        "Verified ALMA receipts, signed controls, injection counts and independent CO comparisons."
    )


if __name__ == "__main__":
    check()
