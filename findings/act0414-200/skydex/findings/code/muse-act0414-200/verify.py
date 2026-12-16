"""Check saved spectra offline or rerun all measurements on the ESO data."""

from measure import *
import argparse, subprocess, tempfile


def verify():
    files = read("inputs.csv")
    assert len(files) == len({t["science_sha"] for t in files}) == 25
    assert len(set(" ".join(t["raw"] for t in files).split())) == 8
    assert len({t["date"][:10] for t in files}) == 2
    assert len(set(t["obs"] for t in files)) == 4
    assert len(read("selection.csv")) == 246
    records = summarize(BASE)
    for t, u in zip(records, read("results.csv"), strict=True):
        for key, s in t.items():
            if str(s) != u[key]:
                assert np.isclose(float(s), float(u[key]), atol=0.000001)
        if t["line"] == "O3":
            assert abs(t["z"] - 0.71085) < 0.0002
        if t["blocks"] == "01234" and t["line"] == "weak":
            assert abs(t["z"] - 0.71085) < 0.0001
    both = {t["line"]: t for t in records if t["blocks"] == "01234" and t["r"] == 3.5}
    z = both["O3"]["z"]
    print(
        "z",
        z,
        "oxygen ratio",
        both["O3"]["flux_1e20"] / both["weak"]["flux_1e20"],
        "lookback",
        Planck18.lookback_time(z),
    )
    print("Position", read("position.csv")[0])
    for t in read("field.csv"):
        if t["sign"] == "1" and t["rank"] == "1":
            assert (t["x"], t["y"]) == ("111", "118")
    c = read("contrast.csv")
    for loc in ["A", "neg1", "neg2", "west", "pos2"]:
        print(
            loc,
            "median [O III] 5008 control",
            np.median(
                [
                    float(t["score"])
                    for t in c
                    if t["location"] == loc and t["line"] == "O3"
                ]
            ),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    verify()
    if args.archive:
        with tempfile.TemporaryDirectory() as temp:
            for name in ["measure", "field", "contrasts"]:
                subprocess.run(
                    [
                        sys.executable,
                        str(BASE / (name + ".py")),
                        str(args.archive.resolve()),
                    ],
                    cwd=temp,
                    check=True,
                )
            for file in Path(temp).glob("*.csv"):
                if file.read_bytes() == (BASE / file.name).read_bytes():
                    continue
                with file.open() as f, (BASE / file.name).open() as g:
                    for x, y in zip(csv.reader(f), csv.reader(g), strict=True):
                        for a, b in zip(x, y, strict=True):
                            if a != b:
                                assert np.isclose(
                                    float(a), float(b), atol=1e-5, equal_nan=True
                                )
        print("ESO science hashes and re-extraction passed")
