"""Exploratory resolved [O II] alternatives for every repeated trial, including negatives."""

from vet import *


def run_doublets(f):
    trials = read(f + "-tests.csv")
    d = np.load(f + "-spectra.npz")
    v = d["wave"][0]
    flux = d["spec"]
    out = []
    for t in trials:
        if t["repeat"] != "1":
            continue
        f_i = flux[:, int(t["id"])]
        sign = int(t["sign"])
        for line, other in [(3729.875, 3727.092), (3727.092, 3729.875)]:
            z = vac(float(t["air"])) / line - 1
            p = air(other * (1 + z))
            a = test(v, f_i, p, sign, f)
            if a is None:
                continue
            row = dict(
                id=t["id"],
                sign=sign,
                assumed=line,
                z=round(z, 6),
                predicted=round(p, 3),
                early=a[0],
                late=a[1],
            )
            for label, lam in dict(
                Ne=3869.86, Hd=4102.89, Hg=4341.68, Hb=4862.68, O3=5008.24
            ).items():
                b = test(v, f_i, air(lam * (1 + z)), sign, f)
                row[label] = "" if b is None else "/".join(map(str, b[:3]))
            out.append(row)
    save(f + "-doublets.csv", out)
    print(
        f,
        len(out),
        [(t["id"], t["sign"], t["z"]) for t in out if min(t["early"], t["late"]) > 5],
    )


if __name__ == "__main__":
    run_doublets(sys.argv[1])
