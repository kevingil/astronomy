"""Render the independent survey behind the Legacy Surveys catalog associations."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

url = "https://www.legacysurvey.org/viewer/fits-cutout?ra=62.79567&dec=-48.3276&size=140&pixscale=0.2&layer=ls-dr10&bands=griz"


def make():
    cache.mkdir(exist_ok=True, parents=True)
    p = cache / "ls-sw.fits"
    if not p.exists():
        r = requests.get(url, timeout=40)
        r.raise_for_status()
        p.write_bytes(r.content)
    if (
        hashlib.sha256(p.read_bytes()).hexdigest()
        != "21dcb5ac38c4a51358bc020c3ac6d9a758b594d5c0bf727cad8fad6f114ae6ef"
    ):
        print("Legacy Survey cutout changed, check before interpreting")
    m, h = fits.getdata(p, header=True)
    assert m.shape == (4, 140, 140) and h["BANDS"] == "griz"
    w = WCS(h, naxis=2)
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.7), layout="constrained")
    for ax, data, band in zip(axes, m, h["BANDS"]):
        ax.imshow(
            np.arcsinh(data / 0.001), origin="lower", cmap="gray", vmin=-1, vmax=6
        )
        for row in read("../muse/core-trials"):
            if row["id"] not in ("189", "190"):
                continue
            a, b = w.all_world2pix([[float(row["ra"]), float(row["dec"])]], 0)[0]
            ax.add_artist(plt.Circle((a, b), 4, fill=False, color="#ffc140", lw=1.3))
            ax.text(a + 3, b + 5, row["id"], color="#ffc140", fontsize=9)
        ax.set(xlim=(17, 122), ylim=(17, 122), xticks=[], yticks=[], title=band)
    fig.suptitle(
        "Legacy Surveys DR10   •   21″ square   •   MUSE line peaks in gold",
        fontsize=13,
    )
    fig.savefig("legacy.png", dpi=130)


if __name__ == "__main__":
    make()
