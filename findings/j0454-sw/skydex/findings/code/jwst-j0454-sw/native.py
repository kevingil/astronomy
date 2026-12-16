"""Direct detector-space checks with all nonzero data-quality flags excluded."""

from detector import save, Path
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad


def test(path):
    q, j, d = path.stem.split("-")
    zref = 6.333064
    data = np.load(path)
    e, n, w, flux, dq, err, slit, y, x = [
        data[t] for t in ["e", "n", "w", "SCI", "DQ", "ERR", "REGIONS", "y", "x"]
    ]
    r = np.hypot(e, n)
    clean = (dq == 0) & np.isfinite(flux) & np.isfinite(err) & (err > 0)
    out = []
    spectra = []
    for line, rest in (
        [("5008", 0.500824), ("4960", 0.4960295), ("Hb", 0.486268)]
        if d == "1"
        else [("Ha", 0.656461)]
    ):
        v = 299792.458 * (w.astype(float) / (rest * (1 + zref)) - 1)
        for rad in [0.16, 0.2, 0.25]:
            ap = r < rad
            sig = abs(v) < 145
            side = (abs(v) > 430) & (abs(v) < 1100)
            take = ap & sig
            b = np.full_like(flux, np.nan)
            for a in np.unique(y[ap & (abs(v) < 420)]):
                use = (y == a) & side & clean & (r < rad + 0.05)
                if use.sum() >= 6:
                    b[(y == a) & ap] = np.median(flux[use])
            keep = ap & clean & np.isfinite(b)
            good = keep & sig
            if good.sum() < 3:
                continue
            f = flux.astype(float) - b
            ids = np.unique(slit[good])
            use = keep & (abs(v) < 410)

            def res(p):
                h, vel, sigma, offset = p
                return (
                    h * np.exp(-0.5 * ((v[use] - vel) / sigma) ** 2) + offset - f[use]
                ) / err[use]

            sol = least_squares(
                res,
                [max(0.01, np.median(f[good])), 0, 65, 0],
                bounds=([0, -135, 20, -np.inf], [100, 135, 180, np.inf]),
                loss="soft_l1",
            )
            height, vel, sigma, zero = sol.x
            # Drop each IFU slice in turn. Use the minimum mean over surviving samples.
            drop = [
                np.mean(f[good & (slit != s)])
                for s in ids
                if np.any(good & (slit != s))
            ]
            out.append(
                dict(
                    target=q,
                    j=j,
                    det=d,
                    line=line,
                    rad=rad,
                    n=take.sum(),
                    nonzero=np.sum(take & (dq != 0)),
                    kept=good.sum(),
                    regions=len(ids),
                    mean=np.mean(f[good]),
                    median=np.median(f[good]),
                    min_drop=min(drop, default=np.nan),
                    amplitude=height,
                    dv=vel,
                    sigma=sigma,
                    z=(1 + zref) * (1 + vel / 299792.458) - 1,
                    xmed=np.median(x[good]),
                    ymed=np.median(y[good]),
                )
            )
            if rad == 0.2:
                for vel0 in np.arange(-360, 361, 60):
                    pixels = use & (abs(v - vel0) < 30)
                    if pixels.sum():
                        spectra.append(
                            dict(
                                target=q,
                                j=j,
                                line=line,
                                velocity=vel0,
                                median=np.median(f[pixels]),
                                mean=np.mean(f[pixels]),
                                n=pixels.sum(),
                            )
                        )
    return out, spectra


if __name__ == "__main__":
    rows = []
    spec = []
    for path in sorted(Path(".").glob("J*-?-?.npz")):
        a, b = test(path)
        rows += a
        spec += b
    save("native.csv", rows)
    save("profiles.csv", spec)
    for row in rows:
        if row["rad"] == 0.2:
            print(
                row["target"],
                row["line"],
                row["j"],
                row["n"],
                row["kept"],
                row["regions"],
                *[round(row[k], 5) for k in ["mean", "median", "min_drop", "z"]],
            )
