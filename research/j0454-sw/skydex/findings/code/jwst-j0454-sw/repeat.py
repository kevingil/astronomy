"""Oxygen doublet tests on extracted exposures, and on coadded cube at the same center."""

import numpy as np
from scipy.special import ndtr
from archive import save
from astropy.io import fits
from astropy.wcs import WCS
from scipy.stats import median_abs_deviation as mad

z = 6.33306392
cent = np.array([5008.24, 4960.295]) * (1 + z)
rows = []
for j in range(5):
    d = np.load("J0454.npz" if not j else f"d{j}-1.npz")
    if not j:
        w = WCS(fits.Header.fromstring(d["h"].item())).celestial
        x, y = w.world_to_pixel_values(73.50727603, -44.80912031)
        area = abs(np.linalg.det(w.pixel_scale_matrix)) * (np.pi / 180) ** 2
        v = d["v"] * 1e4
    else:
        x, y = d["x"], d["y"]
        x, y = x - 0.03656, y - 0.37841
        v = d["v"]
    a = d["a"].astype(float)
    yy, xx = np.indices(a.shape[1:])
    rr = np.hypot(xx - x, yy - y)
    m = rr < 3.8
    b = np.c_[
        np.exp(-0.5 * (rr[m] / 0.93) ** 2) / (2 * np.pi * 0.93**2),
        np.ones(m.sum()),
        xx[m] - x,
        yy[m] - y,
    ]

    def fit(t):
        f = np.isfinite(t)
        return np.linalg.lstsq(b[f], t[f], rcond=None)[0][0] if f.sum() > 9 else np.nan

    f = (
        np.array([fit(t) for t in a[:, m]])
        * 10
        * area
        * abs(np.gradient(2.99792458e18 / v))
    )
    cover = np.isfinite(a[:, rr < 3]).mean(axis=1)
    for win in (405, 850):

        def strength(lam):
            vel = (v / lam - 1) * 299792.458
            u = abs(vel) < win
            if u.sum() < 11 or not np.isfinite(f[u]).all():
                return np.nan
            step = np.median(np.diff(vel[u]))
            g = ndtr((vel[u] + step / 2) / 51) - ndtr((vel[u] - step / 2) / 51)
            return np.linalg.lstsq(
                np.c_[g, np.ones(u.sum()), vel[u] / 400], f[u], rcond=None
            )[0][0]

        def pair(dv):
            return np.array([strength(t * (1 + dv / 299792.458)) for t in cent])

        large, small = pair(0)
        nulls = []
        for dv in np.arange(-6300, 6301, 125):
            ll = cent * (1 + dv / 299792.458)
            if (
                min(
                    abs(299792.458 * (l / t - 1))
                    for l in ll
                    for t in [*cent, 4862.68 * (1 + z)]
                )
                < win + 125
            ):
                continue
            test = pair(dv)
            if np.isfinite(test).all():
                nulls.append(test[0] - 2.98 * test[1])
        cov = min(cover[abs(v - lam) < 18].min() for lam in cent)
        rows.append(
            dict(
                dither=j,
                window=win,
                coverage=cov,
                large=large,
                small=small,
                ratio=large / small,
                residual=large - 2.98 * small,
                n=len(nulls),
                med=np.median(nulls),
                scatter=mad(nulls, scale="normal"),
            )
        )
save("doublet", rows)
