"""Approximate local sky-profile sensitivity check. STAT is a variance, not an LSF."""

from sky import cache, root, fits, csv
from astropy.wcs import WCS
from scipy.optimize import least_squares
import numpy as np
import os, hashlib
from pathlib import Path


def rows(p):
    with open(p) as f:
        return list(csv.DictReader(f))


out = []
for j, offset in enumerate(rows(root / "alignment.csv")):
    for key, lam in [("sky", 6300.3), ("O2", 7144.4)]:
        p = cache if key == "sky" else Path(os.environ["INNER"])
        hd = fits.open(p / f"{j}-{key}.fits")
        d = hd["STAT"].data
        if key == "sky":
            assert (
                hashlib.sha256(d.tobytes()).hexdigest()
                == rows("sky.csv")[j]["stat_sha"]
            )
        u = (
            WCS(hd["DATA"].header).spectral.pixel_to_world_values(np.arange(len(d)))
            * 1e10
            - lam
        )
        use = abs(u) < 5
        y, x = np.indices(d.shape[1:])
        R = hd[0].header["SPEC_RES"]
        s0 = 7163.6 / R / 2.35482
        for radius in (3.5, 6):
            line = []
            for region, px, py in [("A", 132, 96), ("B", 153, 121)]:
                rr = np.hypot(x - px - float(offset["x"]), y - py - float(offset["y"]))
                f = np.nanmedian(d[use][:, rr <= radius], axis=1)
                w = u[use]
                f = f / np.median(f)

                def err(q):
                    c, s, a, b, t = q
                    return a * np.exp(-0.5 * ((w - c) / s) ** 2) + b + w * t - f

                q = least_squares(
                    err,
                    [0, 1, f.max() - f.min(), f.min(), 0],
                    bounds=([-1.5, 0.45, 0, 0, -1], [1.5, 2, 1000, 5, 1]),
                ).x
                obs = float(
                    next(
                        r["sigma_A"]
                        for r in rows(root / "results.csv")
                        if r["ap"] == "fixed"
                        and r["blocks"] == str(j)
                        and r["region"] == region
                    )
                )
                line.append((obs, q[1], q[0], q[2]))
            (a, pa, ca, ha), (b, pb, cb, hb) = line
            # Normalize local variance-width ratio to the product's nominal resolution.
            sa, sb = s0 * np.array([pa, pb]) / np.mean([pa, pb])
            out.append(
                dict(
                    night=j,
                    sky_A=lam,
                    radius=radius,
                    proxy_a=pa,
                    proxy_b=pb,
                    shift_BA=cb - ca,
                    height_a=ha,
                    height_b=hb,
                    obs_a=a,
                    obs_b=b,
                    nominal_sigma=s0,
                    corrected_var_a=a * a - sa * sa,
                    corrected_var_b=b * b - sb * sb,
                    needed_sigma_b=np.sqrt(b * b - a * a + s0 * s0),
                )
            )
        hd.close()
with open("resolution.csv", "w") as f:
    w = csv.DictWriter(f, out[0], lineterminator="\n")
    w.writeheader()
    for row in out:
        w.writerow({k: round(v, 5) for k, v in row.items()})
