from pathlib import Path
import hashlib, requests
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from scipy.stats import binom
from scipy.ndimage import maximum_filter
from astropy.table import Table

center = (350.34767, 11.94228)


def proj(crpix, crval, delta):
    w = WCS(naxis=2)
    w.wcs.crpix = crpix
    w.wcs.crval = crval
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = delta
    return w


sky = proj([0, 0], center, [1 / 3600, 1 / 3600])


def read(manifest=Path(__file__).with_name("manifest.txt"), split=True):
    rows = []
    lines = manifest.read_text().splitlines()
    for ix, line in enumerate(lines):
        n, file, sha, _ = line.split()
        path = Path(file)
        if not path.exists():
            response = requests.get(
                f"https://cxc.cfa.harvard.edu/cdaftp/byobsid/{n[-1]}/{n}/primary/{file}",
                timeout=120,
            )
            response.raise_for_status()
            path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError(file)
        with fits.open(path) as hd:
            tab = hd["EVENTS"]
            h = tab.header
            a = tab.data
            ok = (
                (a["energy"] >= 500)
                & (a["energy"] <= 7000)
                & np.isin(a["grade"], [0, 2, 3, 4, 6])
                & (a["ccd_id"] <= (9 if split else 3))
            )
            a = a[ok]
            assert tab.columns.names[10:12] == ["x", "y"] and h["TCTYP11"] == "RA---TAN"
            w = proj(
                *[
                    [h[k + str(i)] for i in (11, 12)]
                    for k in ("TCRPX", "TCRVL", "TCDLT")
                ]
            )
            xy = sky.all_world2pix(w.all_pix2world(np.c_[a["x"], a["y"]], 1), 1)
            rows.append(
                np.column_stack(
                    [
                        xy,
                        np.full(len(a), int(n)),
                        np.full(
                            len(a),
                            (
                                (1 if ix < len(lines) // 2 else 2)
                                if split
                                else int(h["DATE-OBS"][:4])
                            ),
                        ),
                        *[
                            a[k]
                            for k in [
                                "energy",
                                "time",
                                "ccd_id",
                                "chipx",
                                "chipy",
                                "grade",
                            ]
                        ],
                    ]
                )
            )
    return np.vstack(rows)


def counts(tree, pts, r):
    return tree.query_ball_point(pts, r, return_length=True)


def measure(tree, pts):
    on = counts(tree, pts, 2)
    off = counts(tree, pts, 15) - counts(tree, pts, 6)
    return on, off


def search(a):
    d, v = [cKDTree(a[a[:, 3] == year, :2]) for year in [1, 2]]
    yy, xx = np.mgrid[-300:301, -300:301]
    grid = np.c_[xx.ravel(), yy.ravel()]
    c = counts(d, grid, 2).reshape(xx.shape)
    sel = (xx**2 + yy**2 <= 300**2) & (c >= 10) & (maximum_filter(c, size=5) == c)
    pts = []
    for y, x in sorted(zip(*np.where(sel)), key=lambda yx: -int(c[yx])):
        p = np.array([xx[y, x], yy[y, x]])
        if all(np.linalg.norm(p - q) > 5 for q in pts):
            pts.append(p)
    pts = np.asarray(pts)
    if not len(pts):
        raise ValueError("No qualifying discovery peaks")
    on, off = measure(d, pts)
    yes, no = measure(v, pts)
    num = np.array(
        [
            len(set(a[(a[:, 3] == 2) & (np.linalg.norm(a[:, :2] - p, axis=1) <= 2), 2]))
            for p in pts
        ]
    )
    p2 = np.minimum(1, len(pts) * binom.sf(yes - 1, yes + no, 8 / (189 + 8)))
    passed = (p2 < 0.001) & (yes >= 8) & (num >= 2)
    ra, dec = sky.all_pix2world(pts, 1).T
    out = Table(
        [
            np.arange(1, len(pts) + 1),
            ra,
            dec,
            *pts.T,
            on,
            off,
            yes,
            no,
            num,
            p2,
            passed,
        ],
        names="id ra dec x y d_on d_off v_on v_off v_obs adjusted_p2 pass".split(),
    )
    out.write("peaks.csv", overwrite=True)
    print(len(pts), sum(passed))


if __name__ == "__main__":
    search(read())
