"""Re-evaluate selected hypotheses using the archived split measurements."""
import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(relative):
    with (ROOT / relative).open() as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read("spt0411-inner/skydex/findings/code/muse-spt0411-inner/results.csv")
    fixed = {(r["region"], r["blocks"]): r for r in rows if r["ap"] == "fixed"}
    velocity = []
    for j in "0123":
        a, b = (fixed[k, j] for k in "AB")
        dv = 299792.458 * (float(b["z"]) - float(a["z"])) / 1.9219
        velocity.append(dv)
        print("Inner block", j, "B minus A km/s", round(dv, 2),
              "fitted widths A and B in Angstrom", a["sigma_A"], b["sigma_A"])
    print("Mean velocity differences omitting one night",
          [round(mean(velocity[:i] + velocity[i+1:]), 2) for i in range(4)])
    native = read("repeat-ifu/native.csv")
    for phase in ["early", "late"]:
        features = {r["line"]: r for r in native if r["field"] == "J0224-4711" and r["phase"] == phase}
        # Test a conservative requirement for Balmer confirmation in each visit.
        for line in ["Ha", "Hb", "weak"]:
            r = features[line]
            dv = 299792.458 * (float(r["z"]) - float(features["OIII"]["z"])) / 7.5211
            print("J0224", phase, line, "offset km/s", round(dv, 2), "peak/MAD", r["peak_mad"])
    signed = read("spt-ne/isolated/results.csv")
    for sign in ["1", "-1"]:
        selected = [int(r["repeat"]) for r in signed if r["sign"] == sign]
        print("SPT isolated", sign, "repeats", sum(selected), "of", len(selected))
    for row in read("spt-ne/kinematics/models.csv"):
        if row["k"] == "O3" and row["mode"] in {"smooth", "two"}:
            print("226", row["train"], row["mode"], "full and gap",
                  *[round(float(row[k]), 2) for k in ["full", "gap"]])


if __name__ == "__main__":
    main()
