"""Verify the decision against locally retained measurements without downloads."""

import csv
from pathlib import Path


def rows(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def check():
    assert len(rows("exposures")) == 44
    for f in ["exposures", "mm", "muse", "imprints", "gemini", "priority"]:
        assert all(
            r["status"] == "200" and int(r["bytes"]) > 0 and len(r["sha256"]) == 64
            for r in rows(f)
        )
    assert all(r["IS_IMPRT"] == "True" for r in rows("calibration"))
    main = [r for r in rows("dithers") if r["west"] == "1.705" and r["line"] == "O3"]
    assert len(main) == 22 and len({r["file"] for r in main}) == 22
    positive = [r for r in main if r["score"] and float(r["score"]) > 0]
    assert len(positive) == 21 and sum(float(r["score"]) >= 3 for r in positive) == 19
    assert sum(r["file"].startswith("jw04691") for r in positive) == 8
    assert (
        len(
            [
                r
                for r in rows("gauss")
                if r["line"] == "O3" and -45 < float(r["dv_qso"]) < -34
            ]
        )
        == 2
    )
    for phase in ["early", "late"]:
        fixed = {
            r["line"]: r
            for r in rows("lines")
            if r["phase"] == phase and r["r"] == "0.2" and r["mode"] == "plain"
        }
        assert len(fixed) == 12 and 2.3 < float(fixed["O3"]["flux"]) < 2.5
        assert all(float(fixed[k]["score"]) > 3 for k in ["O3", "O3w", "Ha", "Hb"])
        assert all(
            abs(float(v["score"])) < 3
            for k, v in fixed.items()
            if k not in ["O3", "O3w", "Ha", "Hb"]
        )
    assert len(rows("blanks")) >= 12
    for line in ["O3", "Ha"]:
        assert all(
            abs(float(r["score"])) < 3 for r in rows("blanks") if r["line"] == line
        )
    assert len(rows("models")) == len(rows("flex")) == 18
    assert all(float(r["fraction"]) > 0.07 for r in rows("models") if r["line"] == "O3")
    assert any(float(r["improvement"]) < 0 for r in rows("flex") if r["line"] == "O3")
    assert len(rows("radio")) >= 20 and all(
        float(r["score"]) < 3 for r in rows("radio")
    )
    assert len(rows("lyman")) == 40 and all(
        float(r["score"]) < 3 for r in rows("lyman")
    )
    assert len(rows("gmos")) == 16 and all(
        float(r["corr"]) > 0.85 and float(r["score"]) < 3 for r in rows("gmos")
    )
    assert len(rows("aux")) == 7 and len(rows("trace")) == 112
    assert len({r["file"] for r in rows("trace") if r["within"] == "True"}) == 2
    assert len(rows("robustness")) == 48
    assert len(rows("continuum")) == 64 and len(rows("subsets")) == 26
    assert (
        sum(len(r["exposures"]) == 3 and float(r["OIII"]) >= 2 for r in rows("subsets"))
        == 17
    )
    assert float(rows("sensitivity")[2]["actual"]) < 2
    assert int(rows("sky")[0]["within60"]) == 0 and rows("sky")[0]["mentions"] == ""
    print(
        "Checked LE3 identity evidence, individual exposures, multi-line limits, spatial alternatives, grism, MUSE, Gemini, radio and SkyDex tables."
    )


if __name__ == "__main__":
    check()
