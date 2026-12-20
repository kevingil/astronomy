"""Retrospective lens transfer. Outer-only masses are frozen before either oxygen map is used."""

import sys, os
from pathlib import Path

ab = Path(__file__).resolve().parents[2] / "ab"
sys.path.insert(0, str(ab / "inversion"))
import mass as m
from data import A, B, cen, X, Y, read, save, cube, np
from scipy.optimize import root, least_squares
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.stats import median_abs_deviation as mad
from astropy.io import fits

raw, w, seeing = cube()
maps = gaussian_filter(np.nan_to_num(raw), (0, 0, 1, 1))
im = maps[:, abs(w - 7163.6) < 7.8].sum(1)
early = im[:2].mean(0)
late = im[2:].mean(0)
r = np.hypot(X, Y)


def profile(point, group):
    pix = cen + point / 0.2
    ix, iy = np.floor(pix).astype(int)
    sub = maps[group, :, iy : iy + 2, ix : ix + 2].mean(0)
    a, b = pix - [ix, iy]
    f = sub @ np.array([1 - a, a]) @ np.array([1 - b, b])
    use = abs(w - 7163.6) < 13
    u = w[use] - 7163.6
    s = np.array([3727.092, 3729.875]) * 1.9219
    k = (1e4 / s) ** 2
    wav = s / (1 + 1e-8 * (8342.13 + 2406030 / (130 - k) + 15997 / (38.9 - k))) - 7163.6

    def err(p):
        v, width, blue, red, c = p
        return (
            np.exp(-0.5 * ((u[:, None] - wav - v) / width) ** 2) @ [blue, red]
            + c
            - f[use]
        )

    q = max(1, f[use].max())
    fit = least_squares(
        err,
        [0, 1.3, 0.7 * q, q, 0],
        bounds=([-4, 0.65, 0, 0, -np.inf], [4, 3.5, np.inf, np.inf, np.inf]),
        x_scale="jac",
    ).x
    v, width, blue, red, c = fit
    noise = mad(f[abs(w - 7163.6) > 13], scale="normal")
    return np.array(
        [
            v * 299792.458 / 7163.6,
            width,
            red / max(0.01, blue),
            min(blue, red) / noise,
            f[abs(w - 7163.6) < 7.8].sum(),
        ]
    )


# Use all bright local maxima on B's side and the fixed B map peak.
print(
    "seeing", seeing, "mad", mad(early[(r > 8) & (r < 13)], scale="normal"), flush=True
)
peaks = (
    (early == maximum_filter(early, size=5))
    & (early > 0.18 * early.max())
    & (np.hypot(X - B[0], Y - B[1]) < 3)
)
pts = np.stack([X[peaks], Y[peaks]], 1)
print("peaks", pts, "A B", A, B, flush=True)
samples = [B]
for p in pts[np.argsort(-early[peaks])]:
    if min(np.linalg.norm(p - z) for z in samples) > 0.8:
        samples.append(p)
# Probe the surrounding resolved structure even if there are few distinct maxima.
for d in (1.0, 2.0):
    for t in np.arange(8) * np.pi / 4:
        p = B + d * np.array([np.cos(t), np.sin(t)])
        if (
            min(np.linalg.norm(p - z) for z in samples) > 0.79
            and profile(p, slice(0, 2))[3] >= 5
        ):
            samples.append(p)
print("samples", len(samples), flush=True)
for p in [A, B]:
    print("profiles", p, profile(p, slice(0, 2)), profile(p, slice(2, 4)), flush=True)
grid = np.mgrid[-7:7.01:0.16, -7:7.01:0.16].reshape(2, -1).T
grid = grid[(np.linalg.norm(grid, axis=1) < 7.7) & (grid.sum(1) / 2**0.5 < 0.95)]
rows = []
for row in read(ab / "decision/mg.csv"):
    assert row["mode"] == "arc"
    par = np.fromstring(row["params"], sep=" ")[:11]
    mapped = m.coords(par, grid)
    for i, p in enumerate(samples):
        goal = m.coords(par, p[None])[0]

        def eq(q):
            return m.coords(par, q[None])[0] - goal

        roots = []
        for seed in [
            *grid[np.linalg.norm(mapped - goal, axis=1) < 0.12][::3],
            A,
            *grid[::157],
        ]:
            sol = root(eq, seed)
            z = sol.x
            if (
                np.linalg.norm(sol.fun) < 1e-6
                and np.linalg.norm(z) < 7.7
                and z.sum() / 2**0.5 < 0.95
                and all(np.linalg.norm(z - old) > 0.01 for old in roots)
            ):
                roots.append(z)
        before = profile(p, slice(0, 2))
        for j, z in enumerate(roots or [None]):
            rec = dict(
                mass=row["bcg"],
                sample=i,
                peak=int(any(np.linalg.norm(p - pt) < 0.01 for pt in pts)),
                Bx=p[0],
                By=p[1],
                Bv=before[0],
                Bratio=before[2],
                Bcontrast=before[3],
                images=len(roots),
            )
            values = [""] * 11
            if z is not None:
                after = profile(z, slice(2, 4))
                det = np.linalg.det(m.jac(par, np.stack([p, z])))
                values = [
                    *z,
                    np.linalg.norm(z - A),
                    *after,
                    after[0] - before[0],
                    after[2] - before[2],
                    np.sign(det.prod()),
                ]
            rec.update(
                zip(
                    "Ax Ay miss Av width Aratio Acontrast flux dv dr parity".split(),
                    values,
                )
            )
            rows.append(
                {
                    k: round(float(v), 5) if isinstance(v, np.floating) else v
                    for k, v in rec.items()
                }
            )
    print(
        row["bcg"],
        [
            (a["images"], a["miss"], a["dv"], a["dr"])
            for a in rows
            if a["mass"] == row["bcg"] and a["sample"] == 0
        ],
        flush=True,
    )
save("transfer.csv", rows)
# Preserve each template's geometry. Rotate the predicted group around A, never move the reference center.
angles = np.deg2rad(np.arange(0, 360, 15))
tests = []
for model in sorted(set(row["mass"] for row in rows)):
    usable = [
        row
        for row in rows
        if row["mass"] == model
        and row["images"] == 1
        and row["parity"] == -1
        and row["Bcontrast"] >= 5
    ]
    if not usable:
        continue
    for angle in angles:
        co, si = np.cos(angle), np.sin(angle)
        for q in usable:
            a = A + np.array([[co, -si], [si, co]]) @ (np.array([q["Ax"], q["Ay"]]) - A)
            v, s, ratio, c, flux = profile(a, slice(2, 4))
            tests.append(
                dict(
                    mass=model,
                    rotation=round(np.rad2deg(angle)),
                    sample=q["sample"],
                    dv=round(v - q["Bv"], 3),
                    dr=round(ratio - q["Bratio"], 4),
                    contrast=round(c, 2),
                    match=int(
                        c >= 5
                        and abs(v - q["Bv"]) < 30
                        and abs(ratio - q["Bratio"]) < 0.2
                    ),
                )
            )
save("rotation.csv", tests)
for model in sorted(set(t["mass"] for t in tests)):
    counts = [
        sum(t["match"] for t in tests if t["mass"] == model and t["rotation"] == angle)
        for angle in range(0, 360, 15)
    ]
    print(model, "rotation hits", counts)
