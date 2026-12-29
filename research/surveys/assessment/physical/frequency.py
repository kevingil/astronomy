"""Conditional redshift coincidences at small projected separations. Different selection functions."""

from retrieve import cache
import numpy as np, csv, hashlib
from scipy.spatial import cKDTree


def get(n, table):
    f = next(cache.glob("field*" + n + "*"))
    assert hashlib.sha256(f.read_bytes()).hexdigest() == next(
        r["hash"] for r in csv.DictReader(open("fields.csv")) if r["file"] == f.name
    )
    block = f.read_text().split("_" + table + ":\n")[1].split("#Table")[0]
    lines = [s for s in block.splitlines() if s.strip() and not s.startswith("#")]
    return [
        {k: v.strip() for k, v in zip(lines[0].split("\t"), s.split("\t"))}
        for s in lines[3:]
    ]


out = []
rng = np.random.default_rng(20261218)
for name in ["UDF-DR2", "UDF-DR1", "Wide-OII"]:
    if name == "UDF-DR2":
        allrows = get("670", "dr2-main")
        zkey, conf = "zsys", "zconf"
    elif name == "UDF-DR1":
        allrows = get("608", "combined")
        zkey, conf = "zMuse", "Confid"
    else:
        l = get("624", "emlines")
        line = {
            r["MUSE-Wide"]: float(r["Lambda"])
            for r in sorted(l, key=lambda r: float(r["SN"] or 0))
            if r["Ident"] == "O2"
        }
        allrows = get("624", "emobj")
        zkey, conf = "OII", "Conf"
        for r in allrows:
            r["OII"] = str(line.get(r["MUSE-Wide"], 0) / 3727.5 - 1)
    data = np.array(
        [
            [float(t[k]) for k in ("RAJ2000", "DEJ2000", zkey)]
            for t in allrows
            if float(t[conf] or 0) >= 2 and 0.4 < float(t[zkey] or 0) < 1.45
        ]
    )
    x, y, z = data.T
    mat = np.column_stack([x * np.cos(np.deg2rad(y.mean())), y]) * 3600
    pairs = np.array(sorted(cKDTree(mat).query_pairs(7.0)))
    sep = np.linalg.norm(mat[pairs[:, 0]] - mat[pairs[:, 1]], axis=1)
    for cut in [0.4, 0.8]:
        ids = np.where((z > cut) & (z < (1.45 if cut == 0.4 else 1.05)))[0]
        i, j = pairs[(sep >= 2) & np.isin(pairs, ids).all(axis=1)].T

        def dv(q):
            return 299792.458 * abs(q[i] - q[j]) / (1 + (q[i] + q[j]) / 2)

        orig = dv(z)
        random = []
        q = z.copy()
        for _ in range(5000):
            q[ids] = rng.permutation(z[ids])
            random.append(dv(q))
        for vel in (10, 30, 100):
            out.append(
                dict(
                    survey=name,
                    zmin=cut,
                    objects=len(ids),
                    pairs=len(i),
                    kms=vel,
                    matched=sum(orig <= vel),
                    shuffled_mean=round(
                        np.mean(np.sum(np.array(random) <= vel, axis=1)), 4
                    ),
                )
            )
            print(out[-1])
with open("frequency.csv", "w") as f:
    w = csv.DictWriter(f, out[0], lineterminator="\n")
    w.writeheader()
    w.writerows(out)
