"""MUSE continuum and doublet slices, coordinates west/north relative to the BCG."""

from pathlib import Path
import csv, os, hashlib
from astropy.io import fits
from astropy.wcs import WCS
from astropy.cosmology import Planck18
from scipy.ndimage import shift, map_coordinates, gaussian_filter
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
scratch = Path(os.environ.get("J41_CACHE", ROOT / "xrayhunt_runs/ab/j41-cache"))
scratch.mkdir(exist_ok=True, parents=True)
base = ROOT / "findings/spt0411-inner/skydex/findings/code/muse-spt0411-inner"
cache = Path(os.environ.get("INNER", ROOT / "xrayhunt_runs/ab/inner"))


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with open(p, "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


align = read(base / "alignment.csv")
bcg = (62.7956728, -48.32760431)
cen = np.array([132 + 1.086602199973379 / 0.2, 97 + 1.0007459561780025 / 0.2])
A, B = np.array([[-1.0866022, -1.000746], [3.313398, 3.599254]])
ratio = (
    Planck18.angular_diameter_distance(0.424, 0.9219)
    / Planck18.angular_diameter_distance(0.9219)
    / (
        Planck18.angular_diameter_distance(0.424, 1.771)
        / Planck18.angular_diameter_distance(1.771)
    )
).value


def cube(band="O2", c=7163.6):
    products = []
    waves = []
    seeing = []
    for j, r in enumerate(align):
        key = f"{j}-{band}"
        with fits.open(cache / (key + ".fits")) as hd:
            h = hd["DATA"]
            assert hashlib.sha256(h.data.tobytes()).hexdigest() == next(
                t["science_sha"] for t in read(base / "inputs.csv") if t["key"] == key
            )
            seeing.append(hd[0].header["ESO TEL IA FWHM"])
            w = WCS(h.header)
            if not j:
                assert np.allclose(
                    w.celestial.world_to_pixel_values(*bcg)
                    - np.array([float(r[k]) for k in ("dx", "dy")]),
                    cen,
                )
            v = w.spectral.pixel_to_world_values(np.arange(len(h.data))) * 1e10
            d = v - c
            keep = abs(d) < 46
            if band == "Hb":
                keep = (d >= -52) & (d < 6.5)
            a = h.data[keep].astype(float)
            u = d[keep]
            side = (abs(u) > 11) & (abs(u) < 36)
            if band == "Hb":
                side = (u < -10) & (u > -41)
            design = (
                np.column_stack([np.ones(len(u)), u])
                if band != "Hb"
                else np.ones((len(u), 1))
            )
            sub = (
                design @ np.linalg.pinv(design[side]) @ a[side].reshape(side.sum(), -1)
            )
            a -= sub.reshape(a.shape)
            a = shift(
                a,
                (0, -float(r["y"]), -float(r["x"])),
                order=1,
                prefilter=False,
                cval=np.nan,
            )
            products.append(a)
            waves.append(v[keep])
    assert np.ptp(waves, axis=0).max() < 0.03
    return np.array(products), np.mean(waves, axis=0), np.array(seeing)


Y, X = np.indices((206, 206))
X = (X - cen[0]) * 0.2
Y = (Y - cen[1]) * 0.2


def vis():
    a, h = fits.getdata(ROOT / "xrayhunt_runs/ab/catalog/SW-VIS.fits", header=True)
    y, x = np.mgrid[-12:12:0.04, -12:12:0.04]
    u, v = WCS(h).all_world2pix(
        bcg[0] - x / 3600 / np.cos(np.deg2rad(bcg[1])), bcg[1] + y / 3600, 0
    )
    im = map_coordinates(gaussian_filter(a, 0.56), [v, u], order=3)
    return x, y, im


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from scipy.ndimage import maximum_filter

    x, y, im = vis()
    f, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(
        np.arcsinh(im / 0.005),
        extent=(-12, 12, -12, 12),
        vmin=-0.1,
        vmax=5,
        cmap="gray",
        origin="lower",
    )
    ax.set_xticks(np.arange(-12, 13, 2))
    ax.set_yticks(np.arange(-12, 13, 2))
    ax.grid(alpha=0.27)
    for u, v in (A, B):
        ax.plot(u, v, "r+")
    for j, i in np.argwhere(
        (im == maximum_filter(im, 15))
        & (im > 0.017)
        & (x > 2)
        & (x < 10)
        & (y > -8)
        & (y < 6)
    ):
        print(x[j, i].round(2), y[j, i].round(2), im[j, i].round(3))
    a, v, s = cube()
    ax.contour(
        X,
        Y,
        np.mean(a[:, abs(v - 7163.6) < 8].sum(axis=1), axis=0),
        [25, 80],
        colors="c",
        linewidths=0.7,
    )
    ax.set(xlim=(-10, 10), ylim=(-10, 10))
    plt.savefig(str(scratch) + "/j41field.png", bbox_inches="tight")
    print(s, ratio)
