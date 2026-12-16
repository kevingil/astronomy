"""Compare positions with the foreground deflector and existing giant arc."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates


def show():
    fig, axes = plt.subplots(1, 3, figsize=(14, 5), layout="constrained")
    for ax, (k, sub) in zip(axes, [("VIS", False), ("H", False), ("VIS", True)]):
        m, h = fits.getdata(cache / ("SW-" + k + ".fits"), header=True)
        w = WCS(h)
        cx, cy = w.all_world2pix([[62.7956728, -48.32760431]], 0)[0]
        q = gaussian_filter(np.nan_to_num(m), 0.75)
        t = (q - np.nanmedian(q)) / np.nanmedian(abs(q - np.nanmedian(q)))
        if sub:
            py, px = np.indices(m.shape)
            t = t - map_coordinates(t, [2 * cy - py, 2 * cx - px], order=1)
        ax.imshow(
            np.arcsinh(t / 4),
            origin="lower",
            cmap="gray",
            vmin=-1.6 if sub else -0.6,
            vmax=3.6 if sub else 5.5,
        )
        for r in read("../muse/core-trials"):
            id = int(r["id"])
            if id not in [189, 190]:
                continue
            a, b = w.all_world2pix([[float(r["ra"]), float(r["dec"])]], 0)[0]
            print(
                k,
                id,
                "pixel",
                round(a, 2),
                round(b, 2),
                "offset",
                round((cx - a) / 10, 3),
                round((b - cy) / 10, 3),
            )
            ax.add_artist(plt.Circle((a, b), 5, fill=False, color="#ffc140", lw=1.5))
            ax.text(a + 5, b + 5, str(id), color="#ffc140", fontsize=11)
        for txt, ra, dec in [
            ("DES 1", 62.793877, -48.329051),
            ("DES 2", 62.792547, -48.327271),
        ]:
            a, b = w.all_world2pix([[ra, dec]], 0)[0]
            ax.scatter(a, b, s=60, facecolor="none", edgecolor="#74dcff", marker="s")
            ax.text(a - 5, b - 7, txt, color="#74dcff", fontsize=10, ha="right")
        ax.plot(cx, cy, "+", color="#ed73ab", ms=9)
        ax.set(
            xlim=(cx - 105, cx + 105),
            ylim=(cy - 105, cy + 105),
            xticks=[],
            yticks=[],
            title=f"Euclid DR1 deep   •   {k}"
            + ("   •   180° subtraction" if sub else ""),
        )
        ax.plot([cx - 93, cx - 73], [cy - 88, cy - 88], lw=2, c="white")
        ax.text(cx - 83, cy - 80, "2″", ha="center", color="white")
    fig.suptitle(
        "SPT-CL J0411−4819   •   MUSE peaks in gold and earlier DES arc positions in blue",
        fontsize=14,
    )
    fig.savefig("sw.png", dpi=140)


if __name__ == "__main__":
    show()
