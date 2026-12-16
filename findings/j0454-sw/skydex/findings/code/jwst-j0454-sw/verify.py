"""Rebuild the J0454 tests outside the repository. No write access to the input folder needed."""

import argparse, csv, os, sys, tempfile, subprocess, shutil
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def read(name, root=ROOT):
    with (root / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))


def check(flag, what):
    if not flag:
        raise ValueError(what)


def audit(root):
    rows = read("fits", root)
    o = [float(t["z"]) for t in rows if t["line"] == "O3" and int(t["exposure"])]
    check(len(o) == 4 and abs(np.median(o) - 6.333064) < 1e-6, "dither redshifts")
    g = read("glare", root)
    check(
        len(g) == 16
        and all(
            float(t["target"]) > float(t["maximum"]) and int(t["controls"]) >= 17
            for t in g
            if t["line"] != "Hb"
        ),
        "quasar and matched-radius tests",
    )
    print("5008 redshifts", o, "median", np.median(o))
    good = [r for r in read("mask", root) if r["keep"] == "True"]
    check(len(good) == 8 and {r["j"] for r in good} == {"1", "3"}, "interior exposures")
    check([int(r["pairs"]) for r in read("counts", root)] == [11, 10], "signed search")
    check(
        len(read("pairs", root)) == 21
        and not any(int(r["triples"]) for r in read("counts", root)),
        "selection",
    )
    check(abs(float(read("centers", root)[0]["sep"]) - 1.78045) < 0.001, "offset")
    for line in ("O3", "O3w", "Ha"):
        r = next(
            t
            for t in rows
            if t["exposure"] == "0" and t["radius"] == "1.6" and t["line"] == line
        )
        check(abs(float(r["z"]) - np.median(o)) < 0.0006, "line center")
        print(line, "coadd redshift", r["z"])
    ratios = []
    for name, k1, k2, key in [
        ("apertures", "O3", "O3b", "f18"),
        ("lines", "OIII5008", "OIII4960", "flux"),
    ]:
        d = read(name, root)

        def val(k):
            return float(
                next(
                    t[key]
                    for t in d
                    if t["line"] == k
                    and (t.get("width"), t.get("r"), t.get("scale"), t.get("sigma"))
                    in [("150", "1.6", None, None), (None, None, "1", "51")]
                )
            )

        ratios.append(val(k1) / val(k2))
    print("Aperture and weighted ratios", ratios)
    check(np.allclose(ratios, [3.005, 2.233], atol=0.01), "doublet ratios")


def native(root):
    t = [
        r for r in read("native", root) if float(r["rad"]) == 0.2 and r["line"] != "Hb"
    ]
    good = [r for r in t if r["j"] in ("1", "3")]
    check(
        len(good) == 6 and min(float(r["min_drop"]) for r in good) > 0, "slice omission"
    )
    h = next(r for r in t if r["j"] == "4" and r["line"] == "Ha")
    check(
        h["kept"] == "21" and h["n"] == "70" and float(h["min_drop"]) <= 0,
        "weak H-alpha exposure",
    )
    print("Detector test: interior slices pass, H-alpha dither 4 fails as recorded.")


def compare(name, out):
    before, after = read(name), read(name, out)
    check(len(before) == len(after), name + " row count")
    for a, b in zip(before, after):
        for key, value in a.items():
            if value == b[key]:
                continue
            try:
                match = np.isclose(
                    float(value), float(b[key]), rtol=1e-4, atol=1e-6, equal_nan=True
                )
            except ValueError:
                match = False
            check(match, f"{name} {key}: {value} changed to {b[key]}")


def replay(out, detector):
    for f in ROOT.glob("*.py"):
        shutil.copy(f, out)

    def run(task):
        print("Running", task, flush=True)
        subprocess.run(
            [sys.executable, "-B", task + ".py"],
            cwd=out,
            check=True,
            env={
                **os.environ,
                "MPLBACKEND": "Agg",
                "OPENBLAS_NUM_THREADS": "1",
                "MPLCONFIGDIR": str(out / "mpl"),
            },
        )

    for task in [
        "archive",
        "survey",
        "dither",
        "confirm",
        "interior",
        "maps",
        "measure",
        "atlas",
        "lines",
        "repeat",
        "glare",
        "shuffle",
    ]:
        run(task)
        if task == "archive":
            compare("ifu", out)
        if task == "dither":
            compare("parts", out)
    for k in [
        "counts",
        "pairs",
        "fits",
        "mask",
        "interior",
        "controls",
        "spectral_controls",
        "centers",
        "scale",
        "apertures",
        "lines",
        "doublet",
        "glare",
        "rotations",
    ]:
        compare(k, out)
    audit(out)
    shifted = [r for r in read("shifted", out) if r["sign"] == "1"]
    check(
        len(shifted) == 2001
        and sum(
            float(r["minimum"]) >= float(shifted[0]["minimum"]) for r in shifted[1:]
        )
        == 4,
        "shifted patterns",
    )
    if detector:
        run("detector")
        raw = [r for f in sorted(out.glob("J0454-?-?.csv")) for r in read(f.stem, out)]
        check(raw == read("detector"), "calibrated detector hashes")
        run("native")
        compare("native", out)
        native(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tables", action="store_true", help="quick offline consistency test only"
    )
    p.add_argument(
        "--detector",
        action="store_true",
        help="also download calibrated detector arrays and rebuild the slice test",
    )
    p.add_argument("--out", type=Path, help="keep products in this new directory")
    args = p.parse_args()
    audit(ROOT)
    native(ROOT)
    if not args.tables:
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            replay(args.out.resolve(), args.detector)
        else:
            with tempfile.TemporaryDirectory() as tmp:
                replay(Path(tmp), args.detector)
    print("Checks passed")
