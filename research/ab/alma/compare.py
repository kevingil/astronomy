"""Measure the same windows and apertures in independent observations."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from discover import cache, read, save
from lines import C, robust


def check(name):
    a, h = fits.getdata(cache / f"{name}.fits", header=True)
    a = a.squeeze()
    z = max(read("broad"), key=lambda t: float(t["score"]))
    w = WCS(h).celestial
    x, y = w.all_world2pix([[float(z["ra"]), float(z["dec"])]], 0)[0]
    step = h["CDELT2"] * 3600
    f = (h["CRVAL3"] + (np.arange(h["NAXIS3"]) + 1 - h["CRPIX3"]) * h["CDELT3"]) / 1e9
    yy, xx = np.indices(a.shape[1:])
    east = (x - xx) * step
    north = (yy - y) * step
    r = np.hypot(east, north)
    sky = (r > 0.85) & (r < 1.15)
    off = (f < 107.19) | (f > 107.42)
    cube = (a - a[off].mean(0)) * 1000
    dv = C * abs(f[1] - f[0]) / 107.3
    norm = np.pi * h["BMAJ"] * h["BMIN"] / (4 * np.log(2) * h["CDELT2"] ** 2)
    spec = cube[:, r < 0.4].sum(1) / norm
    signal = (f >= 107.21) & (f < 107.39)
    freq = np.average(f[signal], weights=spec[signal])
    pick = (f >= 107.21) & (f < 107.24)
    # position and integration intervals fixed by original discovery observation
    e = next(
        q
        for q in read("candidate-peaks")
        if 0.58 < float(q["offset"]) < 0.63 and float(q["score"]) > 6
    )
    xe, ye = w.all_world2pix([[float(e["ra"]), float(e["dec"])]], 0)[0]
    pic = gaussian_filter(cube[pick].mean(0), 0.0324 / step)
    c, s = robust(pic[sky])
    q = (pic - c) / s
    yy0, xx0 = np.unravel_index(
        np.argmax(np.where(np.hypot(xx - xe, yy - ye) * step <= 0.10, q, -np.inf)),
        q.shape,
    )
    local = q[int(round(ye)), int(round(xe))]
    lo, hi = [], []
    for low, high, dst in [(107.21, 107.27, lo), (107.33, 107.39, hi)]:
        img = cube[(f >= low) & (f < high)].mean(0)
        aperture = r < 0.4
        dst.extend(
            np.average(v[aperture], weights=img[aperture]) for v in (east, north)
        )
    # Assess a fixed frequency and width, no maximization over frequency or space.
    filt = gaussian_filter(cube, (0, 0.0324 / step, 0.0324 / step))
    fit = gaussian_filter1d(filt, 0.007812997 / abs(f[1] - f[0]), axis=0)
    plane = fit[np.argmin(abs(f - float(e["freq"])))]
    c, s = robust(plane[sky])
    fixed = (plane[int(round(ye)), int(round(xe))] - c) / s
    return dict(
        name=name,
        bmaj=3600 * h["BMAJ"],
        bmin=3600 * h["BMIN"],
        flux_Jy_kms=spec[signal].sum() * dv / 1000,
        mean_freq_GHz=freq,
        z_if_CO32=345.79599 / freq - 1,
        central_max_mJy=spec[signal].max(),
        sky_rms_mJy=np.std(spec[off]),
        low_east=lo[0],
        low_north=lo[1],
        high_east=hi[0],
        high_north=hi[1],
        east_fixed=fixed,
        east_window=local,
        east_max=q[yy0, xx0],
        east_max_e=east[yy0, xx0],
        east_max_n=north[yy0, xx0],
    )


if __name__ == "__main__":
    rows = [
        check(name)
        for name in [
            "UDS16442-27-candidate",
            "U4-16442-27-repeat",
            "UDS17159-27-repeat",
        ]
    ]
    save("comparison", rows)
