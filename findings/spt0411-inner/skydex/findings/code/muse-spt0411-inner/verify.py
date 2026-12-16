"""Offline consistency checks, or full remeasurement via --archive CACHE."""

from measure import *
import argparse, subprocess, tempfile
from astropy.coordinates import SkyCoord


def check():
    rows = read("inputs.csv")
    assert len(rows) == 20 and len({t["science_sha"] for t in rows}) == 20
    assert len({t["date"][:10] for t in rows}) == 4
    assert len(set(" ".join(t["raw"] for t in rows).split())) == 8
    assert {t["key"] for t in rows} == {f"{j}-{k}" for k in rest for j in range(4)}
    fitrows = measure(BASE)
    saved = read("results.csv")
    assert len(fitrows) == len(saved) == 42
    for a, b in zip(fitrows, saved):
        for k, v in a.items():
            if isinstance(v, str):
                assert v == b[k]
            else:
                assert np.isclose(v, float(b[k]), rtol=1e-5, atol=1.0e-6), (v, b[k])
    for a in fitrows:
        if a["ap"] == "fixed" and len(a["blocks"]) == 1:
            assert abs(a["z"] - 0.9219) < 0.0002 and a["Hb"] > 3 and a["O2"] > 15
        if a["blocks"] == "0123":
            assert abs(a["free_sep"] - 5.347) < 0.12 and abs(a["z"] - 0.9219) < 0.0001
    z = [a["z"] for a in fitrows if a["blocks"] == "0123" and a["ap"] == "fixed"]
    p = [
        SkyCoord(float(t["ra"]), float(t["dec"]), unit="deg")
        for t in read("coordinates.csv")
        if t["block"] == "0"
    ]
    for t in read("controls.csv"):
        if t["line"] == "O2":
            assert min(float(t["A"]), float(t["B"])) > 6 * abs(float(t["minimum"]))
    print("z", *z, "separation", p[0].separation(p[1]).arcsec, "arcsec")
    print(
        "Observed velocity difference (km/s)",
        299792.458 * (z[1] - z[0]) / (1 + np.mean(z)),
    )
    print("Planck18 lookback", Planck18.lookback_time(np.mean(z)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    check()
    if args.archive:
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(
                [sys.executable, str(BASE / "measure.py"), str(args.archive.resolve())],
                cwd=d,
                check=True,
            )
            for name in [
                "coordinates",
                "controls",
                "results",
                "spectra",
                "continuum",
                "oxygen",
            ]:
                file = name + ".csv"
                if (BASE / file).read_bytes() != (Path(d) / file).read_bytes():
                    if name in ["continuum", "oxygen"]:
                        assert np.allclose(
                            np.loadtxt(BASE / file, delimiter=","),
                            np.loadtxt(Path(d) / file, delimiter=","),
                            equal_nan=True,
                        )
                    else:
                        x = read(file)
                        y = read(Path(d) / file)
                        assert len(x) == len(y)
                        for i, j in zip(x, y):
                            for k, v in i.items():
                                if v != j[k]:
                                    assert np.isclose(
                                        float(v), float(j[k]), rtol=1.0e-5, atol=1.0e-6
                                    )
        print("ESO science hashes and re-extraction passed")
