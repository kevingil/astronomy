"""Blind, symmetric signed point/extended source search of the four-window images."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, maximum_filter

from discover import cache, save


def normalize(a, r):
    med = np.zeros(25)
    std = np.ones(25)
    for i in range(24):
        v = a[r == i]
        med[i] = np.median(v)
        std[i] = 1.4826 * np.median(abs(v - med[i]))
    return ((a - med[r]) / std[r]).astype("f")


def run(field):
    maps = []
    ref = None
    for i in [23, 25, 27, 29]:
        a, h = fits.getdata(cache / f"{field}-{i}-mfs.fits", header=True)
        a = a.squeeze()
        yy, xx = a.shape
        if maps:
            for k in ("CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2", "CDELT1", "CDELT2"):
                assert ref[k] == h[k]
        else:
            ref = h
        maps.append(a.reshape(yy // 3, 3, xx // 3, 3).mean(axis=(1, 3)))
    step = 3600 * h["CDELT2"]
    w = WCS(h).celestial
    y, x = np.indices(maps[0].shape)
    radius = step * np.hypot(3 * x + 2 - h["CRPIX1"], 3 * y + 2 - h["CRPIX2"])
    r = np.minimum(radius.astype(int), 24)
    assert np.isfinite(np.array(maps)[:, radius < 24]).all()
    mask = (radius >= 2) & (radius <= 23)
    rows = []
    for width in (0.04, 0.14):
        z = np.stack(
            [normalize(gaussian_filter(a, width / (3 * step)), r) for a in maps]
        )
        total = normalize(z.sum(0), r)
        lo, hi = [normalize(a.sum(0), r) for a in (z[:2], z[2:])]
        omit = np.stack([normalize(z.sum(0) - a, r) for a in z])
        for s in (1, -1):
            b = np.where(mask, s * total, -np.inf)
            maxima = b == maximum_filter(
                b, size=2 * round(max(0.16, 2 * width) / (3 * step)) + 1
            )
            yy, xx = np.where((b > 2) & maxima)
            for rank, j in enumerate(np.argsort(-b[yy, xx]), 1):
                y, x = yy[j], xx[j]
                if rank > 5 and b[y, x] < 4.5:
                    break
                ra, dec = w.all_pix2world([[3 * x + 1, 3 * y + 1]], 0)[0]
                rows.append(
                    dict(
                        field=field,
                        width=width,
                        rank=rank,
                        score=total[y, x],
                        ra=ra,
                        dec=dec,
                        offset=radius[y, x],
                        lo=lo[y, x],
                        hi=hi[y, x],
                        weakest_omit=min(s * omit[:, y, x]),
                        **{f"z{i}": q for i, q in zip([23, 25, 27, 29], z[:, y, x])},
                    )
                )
                if rank <= 2:
                    print(rows[-1], flush=True)
    return rows


if __name__ == "__main__":
    rows = []
    for field in ("UDS16442", "UDS28473"):
        rows.extend(run(field))
        save("broad", rows)
