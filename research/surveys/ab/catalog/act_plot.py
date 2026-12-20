"""Overlay frozen line positions on broadband images, preserving native WCS."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter


def make():
    rows = [r for r in read("../muse/act-trials") if int(r["id"]) in (192, 200)]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    f = fits.getdata(cache / "ACT-FLAG.fits")
    lab = []
    for ax, k in zip(axes.ravel(), ["VIS", "H", "g", "i"]):
        ls = k in "gi"
        m, h = fits.getdata(
            cache / ("ACT-LS.fits" if ls else f"ACT-{k}.fits"), header=True
        )
        w = WCS(h, naxis=2)
        if ls:
            m = m[h["BANDS"].index(k)]
        pix = 0.2 if ls else 0.1
        x, y = w.all_world2pix([[63.5506, -46.2075]], 0)[0]
        q = gaussian_filter(np.nan_to_num(m), 0.65)
        t = (q - np.nanmedian(q)) / np.nanmedian(abs(q - np.nanmedian(q)))
        ax.imshow(np.arcsinh(t / 2), origin="lower", cmap="gray", vmin=-0.6, vmax=5.5)
        for r in rows:
            a, b = w.all_world2pix([[float(r["ra"]), float(r["dec"])]], 0)[0]
            if k == "VIS":
                py, px = np.indices(m.shape)
                z = f[np.hypot(px - a, py - b) <= 5]
                lab.append(
                    dict(
                        trial=r["id"],
                        x=a,
                        y=b,
                        n=len(z),
                        nonzero=np.count_nonzero(z),
                        values=" ".join(map(str, np.unique(z))),
                    )
                )
            ax.add_artist(
                plt.Circle((a, b), 0.6 / pix, fill=False, color="#ffc140", lw=1.5)
            )
            ax.text(
                a + 0.65 / pix, b + 0.6 / pix, r["id"], color="#ffc140", fontsize=12
            )
        ax.set(
            xlim=(x - 16 / pix, x + 16 / pix),
            ylim=(y - 12 / pix, y + 12 / pix),
            xticks=[],
            yticks=[],
            title=("Legacy Surveys DR10" if ls else "Euclid DR1 deep") + "   •   " + k,
        )
        ax.plot(
            [x - 14 / pix, x - 11 / pix], [y - 10 / pix, y - 10 / pix], lw=2, c="white"
        )
        ax.text(x - 12.5 / pix, y - 9 / pix, "3″", ha="center", color="white")
    fig.suptitle(
        "ACT-CL J0414.2−4612   •   MUSE trial positions on broadband images",
        fontsize=14,
    )
    fig.savefig("act.png", dpi=130)
    save("act-flags", lab)


if __name__ == "__main__":
    make()
