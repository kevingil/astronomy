from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

ids = [14, 223, 224, 226, 236, 250]


def make():
    pairs = [("VIS", 1), ("H", 1)]
    fig, axes = plt.subplots(2, 2, figsize=(9, 9), layout="constrained")
    for j, (k, p) in enumerate(pairs):
        m, h = fits.getdata(cache / (k + ".fits"), header=True)
        w = WCS(h)
        print(k, np.nanpercentile(m, [10, 50, 75, 90, 99, 99.9]))
        for i, (ra, dec, labs) in enumerate(
            [(62.81435, -48.31145, [14, 236]), (62.814, -48.31681, [223, 224, 226])]
        ):
            ax = axes[i, j]
            x, y = w.all_world2pix([[ra, dec]], 0)[0]
            q = gaussian_filter(np.nan_to_num(m), 0.75)
            t = (q - np.nanmedian(q)) / np.nanmedian(abs(q - np.nanmedian(q)))
            ax.imshow(
                np.arcsinh(t / 4), origin="lower", cmap="gray", vmin=-0.6, vmax=4.7
            )
            for r in read("../muse/ne-trials"):
                id = int(r["id"])
                if id not in labs:
                    continue
                a, b = w.all_world2pix([[float(r["ra"]), float(r["dec"])]], 0)[0]
                print(k, id, "pixel", round(a, 2), round(b, 2))
                ax.add_artist(
                    plt.Circle((a, b), 4.5, fill=False, color="#ffd260", lw=1)
                )
                ax.text(a + 5, b + 4, str(id), color="#ffd260", fontsize=11)
            ax.set(
                xlim=(x - 65, x + 65),
                ylim=(y - 65, y + 65),
                xticks=[],
                yticks=[],
                title=f"Euclid DR1 deep   •   {k}   •   13″ square",
            )
            ax.plot([x - 57, x - 47], [y - 55, y - 55], lw=2, c="white")
            ax.text(x - 52, y - 50, "1″", ha="center", color="white")
    fig.suptitle(
        "SPT-CL J0411−4819   •   MUSE line peaks on broadband images", fontsize=14
    )
    fig.savefig("ne.png", dpi=145)


if __name__ == "__main__":
    make()
