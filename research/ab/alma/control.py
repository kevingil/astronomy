"""Diagnostic of the non-blind, known AS2UDS0116.0 positive control."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from matplotlib import pyplot as plt
from matplotlib.patches import Ellipse
from scipy.ndimage import gaussian_filter

from discover import cache, read, save
from lines import C, robust


def moments(h, a):
    z = max(read("broad"), key=lambda t: float(t["score"]))
    w = WCS(h).celestial
    x, y = w.all_world2pix([[float(z["ra"]), float(z["dec"])]], 0)[0]
    step = h["CDELT2"] * 3600
    f = (h["CRVAL3"] + (np.arange(h["NAXIS3"]) + 1 - h["CRPIX3"]) * h["CDELT3"]) / 1e9
    Y, X = np.indices(a.shape[1:])
    east = (x - X) * step
    north = (Y - y) * step
    r = np.hypot(east, north)
    noise = (r > 0.85) & (r < 1.15)
    off = (f < 107.19) | (f > 107.42)
    cube = (a - a[off].mean(0)) * 1000
    dv = C * abs(f[1] - f[0]) / 107.3
    norm = np.pi * h["BMAJ"] * h["BMIN"] / (4 * np.log(2) * h["CDELT2"] ** 2)
    inside = r < 0.4
    outer = np.hypot(east - 0.567, north + 0.207) < 0.10
    spec = cube[:, inside].sum(1) / norm
    spc = cube[:, outer].sum(1) / norm
    ranges = [
        (107.21, 107.39),
        (107.21, 107.24),
        (107.24, 107.27),
        (107.27, 107.30),
        (107.30, 107.33),
        (107.33, 107.36),
        (107.36, 107.39),
    ]
    out = []
    lo, hi = ranges[0]
    signal = (f >= lo) & (f < hi)
    freq = np.average(f[signal], weights=spec[signal])
    print(
        "flux Jy km/s",
        spec[signal].sum() * dv / 1000,
        "freq",
        freq,
        "z if CO32",
        345.79599 / freq - 1,
    )
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for ax, (lo, hi) in zip(axes.flat, ranges):
        i = (f >= lo) & (f < hi)
        img = cube[i].mean(0)
        v = gaussian_filter(img, 1.8)
        c, s = robust(v[noise])
        q = (v - c) / s
        py, px = np.unravel_index(q.argmax(), q.shape)
        ra, dec = w.all_pix2world([[px, py]], 0)[0]
        out.append(
            dict(
                lo=lo,
                hi=hi,
                n=int(i.sum()),
                peak_ra=ra,
                peak_dec=dec,
                east=east[py, px],
                north=north[py, px],
                peak=q.max(),
                minimum=q.min(),
                outer=q[outer].max(),
                flux_mJy_kms=spec[i].sum() * dv,
                mean_freq_GHz=np.average(f[i], weights=spec[i]),
            )
        )
        ax.imshow(
            q,
            cmap="magma",
            vmin=-3,
            vmax=16,
            origin="lower",
            extent=[
                east[0, 0] + step / 2,
                east[0, -1] - step / 2,
                north[0, 0] - step / 2,
                north[-1, 0] + step / 2,
            ],
        )
        ax.contour(east, north, q, levels=[4, 8, 12], colors="white", linewidths=0.6)
        ax.add_patch(
            Ellipse(
                (0.68, -0.68),
                h["BMIN"] * 3600,
                h["BMAJ"] * 3600,
                angle=-h["BPA"],
                color="white",
            )
        )
        ax.set(xlim=(0.8, -0.8), ylim=(-0.8, 0.8), title=f"{lo:.2f}–{hi:.2f} GHz")
        ax.set_aspect("equal")
    ax = axes.flat[-1]
    ax.plot(f, spec, c="#58215d", lw=1)
    ax.axhline(0, c="gray", lw=0.8)
    ax.set(
        xlim=(107.1, 107.5),
        xlabel="LSRK frequency (GHz)",
        ylabel="Flux density (mJy)",
        title="0.4″ radius aperture",
    )
    fig.suptitle(
        "AS2UDS0116.0   /   CONDOR off-axis control   •   east left, north up   •   offsets in arcsec",
        fontsize=15,
    )
    return (
        out,
        [dict(freq_GHz=v, central_mJy=i, east_mJy=j) for v, i, j in zip(f, spec, spc)],
        fig,
    )


if __name__ == "__main__":
    a, h = fits.getdata(cache / "UDS16442-27-candidate.fits", header=True)
    out, spec, fig = moments(h, a.squeeze())
    save("control", out)
    save("spectrum", spec)
    fig.savefig("control.png", dpi=115)
