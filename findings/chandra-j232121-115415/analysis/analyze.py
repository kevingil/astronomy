"""Run in a clean scratch directory. Discovery and validation halves are numbered 1 and 2."""

import csv
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.coordinates import SkyCoord
from scipy.stats import binom
from search import read, search, sky, cKDTree, measure

a = read()
search(a)
xy = np.array([-31.0, -137.0])
center = SkyCoord(*sky.all_pix2world([xy], 1)[0], unit="deg")
r = np.linalg.norm(a[:, :2] - xy, axis=1)
on = a[r <= 2]
print("grid", center, "centroid", sky.all_pix2world([on[:, :2].mean(axis=0)], 1))
print("median energy", np.median(on[:, 4]), "hard", sum(on[:, 4] > 2000))
print("centroid std err", on[:, :2].std(axis=0, ddof=1) / np.sqrt(len(on)))


def pval(n, m):
    return min(1, 224 * binom.sf(n - 1, n + m, 8 / 197))


with open("observations.csv", "w") as out:
    w = csv.writer(out)
    w.writerow(
        "obsid date exposure_s roll_deg on off hard ccd min_edge_px unique_pixels unique_times".split()
    )
    for line in Path(__file__).with_name("manifest.txt").read_text().splitlines():
        n, file, _, date = line.split()
        tab = fits.open(file)["EVENTS"]
        h, e = tab.header, tab.data
        # Second implementation, analytic inverse TAN and spherical separation
        xi = np.deg2rad((e["x"].astype(float) - h["TCRPX11"]) * h["TCDLT11"])
        eta = np.deg2rad((e["y"].astype(float) - h["TCRPX12"]) * h["TCDLT12"])
        d0 = np.deg2rad(h["DEC_NOM"])
        den = np.cos(d0) - eta * np.sin(d0)
        ra = np.deg2rad(h["RA_NOM"]) + np.arctan2(xi, den)
        dec = np.arctan2(np.sin(d0) + eta * np.cos(d0), np.hypot(xi, den))
        sep = SkyCoord(ra, dec, unit="rad").separation(center).arcsec
        ok = (
            np.isin(e["grade"], [0, 2, 3, 4, 6])
            & (e["energy"] >= 500)
            & (e["energy"] <= 7000)
        )
        src = e[ok & (sep <= 2)]
        off = sum(ok & (sep > 6) & (sep <= 15))
        b = on[on[:, 2] == int(n)]
        assert sorted(src["time"]) == sorted(b[:, 5])
        assert off == sum((a[:, 2] == int(n)) & (r > 6) & (r <= 15))
        chip = b[:, 7:9]
        w.writerow(
            [
                n,
                date,
                round(h["EXPOSURE"], 2),
                round(h["ROLL_PNT"], 2),
                len(b),
                off,
                sum(b[:, 4] > 2000),
                "+".join(map(str, np.unique(b[:, 6].astype(int)))),
                int(np.minimum(chip - 1, 1024 - chip).min()),
                len(np.unique(chip, axis=0)),
                len(set(b[:, 5])),
            ]
        )
for group in (1, 2):
    b = a[a[:, 3] == group]
    src = on[on[:, 3] == group]
    print(group, "mean", src[:, :2].mean(axis=0), "hard", sum(src[:, 4] > 2000))
    yy, xx = np.mgrid[-60:61:5, -60:61:5]
    grid = np.c_[xx.ravel(), yy.ravel()]
    grid = grid[
        (np.linalg.norm(grid, axis=1) >= 10) & (np.linalg.norm(grid, axis=1) <= 60)
    ]
    counts, _ = measure(cKDTree(b[:, :2]), xy + grid)
    print("controls", len(counts), counts.mean(), counts.max(), sum(counts >= 8))
    if group == 2:
        for drop in ([], [28071, 30584], *[[i] for i in np.unique(b[:, 2])]):
            sub = b[~np.isin(b[:, 2], drop)]
            n, m = measure(cKDTree(sub[:, :2]), xy)
            print("drop", drop, n, m, pval(n, m))
print(
    "local annuli",
    [(i, j, sum((r > i) & (r <= j))) for i, j in [(3, 6), (6, 15), (15, 25)]],
)
