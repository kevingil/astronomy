"""Trace B's observed brightness through fixed outer-arc models into the source plane, then back toward A."""

from retrieve import cache, cat
from pathlib import Path
import sys

sys.path.insert(0, str(cat.parent / "inversion"))
import mass as m
from data import cube, X, Y, A, B, cen, bcg, save, read, np, fits, WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from scipy.stats import spearmanr

raw, w, seeing = cube()


def oxygen(start):
    return np.nansum(raw[start : start + 2, abs(w - 7163.6) < 7.8], axis=(0, 1)) / 2


e, l = oxygen(0), oxygen(2)


def continuum(k):
    img, h = fits.getdata(cache / f"SW-{k}.fits", header=True)
    c = WCS(h).all_world2pix([list(bcg)], 0)[0]
    yy, xx = np.indices(img.shape)
    r = np.hypot(xx - c[0], yy - c[1])
    idx = np.round(r).astype(int)
    prof = np.array([np.median(img[idx == i]) for i in range(idx.max() + 1)])
    residual = img - prof[idx]
    return gaussian_filter(residual, 0.8) - gaussian_filter(residual, 4), c


vis, cv = continuum("VIS")
nir, cn = continuum("H")


def sample(arr, p, center, pix):
    return map_coordinates(arr, (p / pix + center).T[::-1], order=1)


def grid(pt, rad):
    u = np.arange(-rad, rad + 0.001, 0.05)
    xy = np.stack(np.meshgrid(u, u), axis=2)
    return xy.reshape(-1, 2) + pt, xy.shape[:2]


b, shape = grid(B, 2.5)
b = b[np.linalg.norm(b - B, axis=1) < 2.45]
a, shape = grid(A, 2.5)
allowed = (
    (np.linalg.norm(a - A, axis=1) < 2.5)
    & (np.linalg.norm(a, axis=1) > 0.5)
    & (a.sum(1) / 2**0.5 < 0.95)
)
channels = [
    ("oxygen", e, l, cen, 0.2),
    ("visible", vis, vis, cv, 0.1),
    ("infrared", nir, nir, cn, 0.1),
]
sys.path.insert(
    0, str(cat.parents[1] / "spt0411-inner/skydex/findings/code/muse-spt0411-inner")
)
import lens_check as lc

case = next(r for r in lc.read("lens_cases.csv") if r["model"] == "two_flows")


def mock(group):
    s = np.sqrt(np.mean(seeing[group : group + 2] ** 2)) / 0.2 / 2.35482
    return lc.predict(case, X, Y, w[abs(w - 7163.6) < 10], s).sum(0)


channels.extend(
    [
        ("two_flows", mock(0), mock(2), cen, 0.2),
        (
            "oxygen_detail",
            e - gaussian_filter(e, 3),
            l - gaussian_filter(l, 3),
            cen,
            0.2,
        ),
    ]
)
out = []
fig, ax = plt.subplots(2, 4, figsize=(12, 6.5))
u, sh = grid(np.array([1.0, 1.0]), 6.5)


def panel(axis, im, ext, title):
    axis.imshow(im, origin="lower", extent=ext, cmap="inferno", vmin=0, vmax=200)
    axis.set_title(title, fontsize=10)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.add_patch(Circle(A, 0.38, edgecolor="cyan", fill=False, lw=1.2))
    axis.set_facecolor("#202231")


panel(
    ax[0, 0],
    sample(l, u, cen, 0.2).reshape(sh),
    [-5.5, 7.5, -5.5, 7.5],
    "Later oxygen map · A and B",
)
ax[0, 0].add_patch(Circle(B, 0.38, edgecolor="white", fill=False))
ax[0, 0].plot(0, 0, "+", color="white", ms=7)
ext = [A[0] - 2.5, A[0] + 2.5, A[1] - 2.5, A[1] + 2.5]
panel(
    ax[0, 1], sample(l, a, cen, 0.2).reshape(shape), ext, "Measured around A · 5″ field"
)
panel(
    ax[0, 2],
    sample(e, grid(B, 2.5)[0], cen, 0.2).reshape(shape),
    [B[0] - 2.5, B[0] + 2.5, B[1] - 2.5, B[1] + 2.5],
    "Early oxygen at B · 5″ field",
)
ax[0, 2].add_patch(Circle(B, 0.38, edgecolor="white", fill=False))
for idx, row in enumerate(read(cat.parent / "decision/mg.csv")):
    p = np.fromstring(row["params"], sep=" ")[:11]
    # Map observed B pixels to source coordinates. Use a fixed 0.025 arcsec interpolation kernel.
    src = m.coords(p, b)
    d, near = cKDTree(src).query(m.coords(p, a), k=16)
    ok = allowed & (d[:, 0] < 0.04)
    ww = np.exp(-0.5 * (d[ok] / 0.025) ** 2)
    ww /= ww.sum(1)[:, None]
    for name, early, late, center, pix in channels:
        vals = sample(early, b, center, pix)
        pred = (vals[near[ok]] * ww).sum(1)
        angles = np.arange(0, 360, 15)
        correlations = []
        for angle in np.deg2rad(angles):
            c, s = np.cos(angle), np.sin(angle)
            pts = (a[ok] - A) @ np.array([[c, s], [-s, c]]) + A
            obs = sample(late, pts, center, pix)
            correlations.append(spearmanr(obs, pred).statistic)
        out.append(
            dict(
                bcg=row["bcg"],
                band=name,
                area=round(ok.sum() * 0.05**2, 4),
                rho=round(correlations[0], 4),
                other_max=round(max(correlations[1:]), 4),
                other_equal_or_better=sum(
                    np.array(correlations[1:]) >= correlations[0]
                ),
            )
        )
        if name == "oxygen":
            img = np.full(len(a), np.nan)
            img[ok] = pred
            panel(
                ax.flat[3 + idx],
                img.reshape(shape),
                ext,
                "Predicted · scale " + row["bcg"] + "″",
            )
    np.savez(
        cache / ("spt-reconstruction-" + row["bcg"] + ".npz"),
        source_xy=src,
        early=sample(e, b, cen, 0.2),
        image_xy=a[ok],
        predicted=img[ok],
    )
save("reconstruction.csv", out)
fig.suptitle(
    "SPT J0411    /    Can B reproduce the oxygen structure around A?", fontsize=15
)
fig.text(
    0.5,
    0.012,
    "Cyan outlines A. Gray marks areas outside the mapped footprint. Scales are central deflections, not image sizes.",
    ha="center",
    fontsize=9,
)
fig.subplots_adjust(
    left=0.02, right=0.98, bottom=0.07, top=0.88, hspace=0.23, wspace=0.09
)
fig.savefig("spt.png", dpi=145)
