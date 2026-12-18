"""Local photometry, foreground subtraction, point and extended source recovery."""

import numpy as np, csv, hashlib
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.stats import median_abs_deviation as mad
from retrieve import cache
import matplotlib.pyplot as plt


def save(name, rows):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        for row in rows:
            w.writerow(
                {
                    k: round(v, 6) if isinstance(v, np.floating) else v
                    for k, v in row.items()
                }
            )


pos = [63.547706, -46.207190]
centers = [(2.64, -2.05), (-6.16, -4.35), (-5.06, -4.35), (-5.66, -7.45)]


def data(k):
    ls = k in "griz"
    p = cache / ("ACT-" + ("LS" if ls else k) + ".fits")
    a, h = fits.getdata(p, header=True)
    if ls:
        a = a["griz".index(k)] * 3.631
    else:
        assert hashlib.sha256(p.read_bytes()).hexdigest() == next(
            t["cutout"]
            for t in csv.DictReader(open("image_receipts.csv"))
            if t["band"] == "ACT-" + k
        )
        a = a * (10 ** ((23.9 - h["MAGZERO"]) / 2.5))
    pix = 0.2 if ls else 0.1
    cx, cy = WCS(h).celestial.all_world2pix([pos], 0)[0]
    d = round(10 / pix)
    y, x = np.mgrid[round(cy) - d : round(cy) + d, round(cx) - d : round(cx) + d]
    return a[y, x].astype(float), (x - cx) * pix, (y - cy) * pix, pix


def subtract(a, x, y, order):
    # Smooth additive galaxy models with low angular harmonics. Mask the target.
    cols = [np.ones_like(x), x / 10, y / 10, x * y / 100, (x / 10) ** 2, (y / 10) ** 2]
    for i, (cx, cy) in enumerate(centers):
        for s in (0.22, 0.45, 0.9, 1.8, 3.6, 7.2):
            u, v = (x - cx) / s, (y - cy) / s
            g = np.exp(-0.5 * (u * u + v * v))
            cols.extend([g, g * u, g * v])
            if order == 2:
                cols.extend([g * (u * u - v * v), g * u * v])
    mat = np.stack(cols, axis=-1).reshape(a.size, -1)
    use = np.hypot(x, y).ravel() > 1.05
    scale = np.maximum(np.median(a) * 0.5, gaussian_filter(a, 3)).ravel()
    floor = np.median(a) * 0.05
    weights = use / scale
    for _ in range(5):
        rhs = mat.T * weights
        p = np.linalg.solve(rhs @ mat + np.eye(len(cols)) * 0.001, rhs @ a.ravel())
        resid = a.ravel() - mat @ p
        weights = use / scale / np.maximum(1, abs(resid) / (floor + 0.05 * scale))
    return resid.reshape(a.shape)


def interp(a, x, y, pix, u, v):
    return map_coordinates(a, [(v - y[0, 0]) / pix, (u - x[0, 0]) / pix], order=1)


def filt(a, sigma):
    # Difference of Gaussians cancels constant and linear backgrounds.
    return (
        (gaussian_filter(a, sigma) - gaussian_filter(a, 2.5 * sigma))
        * 2
        * np.pi
        * sigma**2
        / (0.5 - 1 / 7.25)
    )


def run():
    phot = []
    inj = []
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.8))
    for ix, k in enumerate(["VIS", "Y", "J", "H", "Q1", "g", "r", "i", "z"]):
        a, x, y, pix = data(k)
        width = dict(VIS=0.18, Q1=0.18, Y=0.35, J=0.36, H=0.38).get(k, 1.2)
        for order in [1, 2]:
            res = subtract(a, x, y, order)
            if ix < 4 and order == 2:
                for ax, img in zip(axs[:, ix], [a, res]):
                    s = np.percentile(abs(res[np.hypot(x, y) < 2]), 80)
                    ax.imshow(
                        np.arcsinh(img / s),
                        origin="lower",
                        extent=[
                            x.min() - 0.05,
                            x.max() + 0.05,
                            y.min() - 0.05,
                            y.max() + 0.05,
                        ],
                        cmap="magma",
                        vmin=-1.6,
                        vmax=3,
                    )
                    ax.add_patch(
                        plt.Circle((0, 0), 0.4, color="cyan", fill=False, lw=1)
                    )
                    ax.set(
                        xlim=(-3, 3), ylim=(-3, 3), xticks=[-2, 0, 2], yticks=[-2, 0, 2]
                    )
                    if ax == axs[0, ix]:
                        ax.set_title("Euclid " + k)
            for size in [0, 0.45, 0.85]:
                sig = np.hypot(width, size) / 2.35482 / pix
                m = filt(res, sig)
                rr = np.hypot(x, y)
                blank = (rr > 1.25) & (rr < 4.8)
                for cx, cy in centers:
                    blank &= np.hypot(x - cx, y - cy) > 1.65
                # Compare with local real backgrounds including residuals from crowding.
                b = np.median(m[blank])
                noise = mad(m[blank], scale="normal")
                flux = interp(m, x, y, pix, np.zeros(1), np.zeros(1))[0] - b
                iy, ixx = np.unravel_index(
                    np.argmax(np.where(rr < 0.85, m, -np.inf)), rr.shape
                )
                phot.append(
                    dict(
                        band=k,
                        order=order,
                        size=size,
                        flux_uJy=flux,
                        local_scatter=noise,
                        contrast=flux / noise,
                        peak_x=x[iy, ixx],
                        peak_y=y[iy, ixx],
                        peak_offset=rr[iy, ixx],
                        peak_contrast=(m[iy, ixx] - b) / noise,
                    )
                )
                if order != 2 or k in "griz" or k == "Q1":
                    continue
                # Inject at local comparison sites with the foreground solution held fixed.
                rng = np.random.default_rng(413)
                select = rng.choice(np.flatnonzero(blank), 250, replace=False)
                baseline = m.ravel()[select] - b
                # Explicit rasterized Gaussian injection incl. kernel sampling and its normalization.
                patch = np.arange(-40, 41)
                psf = np.exp(
                    -0.5 * (patch[:, None] ** 2 + patch[None, :] ** 2) / sig**2
                )
                gain = filt(psf / psf.sum(), sig)[40, 40]
                for level in [2, 3, 4, 5, 6, 8, 10, 15]:
                    f = level * noise
                    output = baseline + gain * f
                    inj.append(
                        dict(
                            band=k,
                            size=size,
                            injected_uJy=f,
                            level=level,
                            positions=len(select),
                            throughput=gain,
                            above_3mad=sum(output > 3 * noise),
                            already_above=sum(baseline > 3 * noise),
                            recovered=sum(
                                (output > 3 * noise)
                                & (baseline < 3 * noise)
                                & (abs(output / f - 1) < 0.5)
                            ),
                        )
                    )
                # Add to the actual masked location before the full model fit at five scatter units.
                obj = np.exp(-0.5 * (rr / (sig * pix)) ** 2)
                f = 5 * noise
                add = a + obj / obj.sum() * f
                out = filt(subtract(add, x, y, order) - res, sig)
                phot[-1]["gain"] = (
                    interp(out, x, y, pix, np.zeros(1), np.zeros(1))[0] / f
                )
    for row in phot:
        row.setdefault("gain", "")
    save("photometry", phot)
    save("injections", inj)
    axs[0, 0].set_ylabel("Original")
    axs[1, 0].set_ylabel("Foreground removed")
    fig.suptitle(
        "ACT J0414    /    The circle marks the oxygen position (radius 0.4″)",
        fontsize=13,
    )
    fig.text(
        0.5,
        0.01,
        "Offsets in arcseconds     •     West to the right, north up     •     Contrast scaled separately in each band",
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("act.png", dpi=135)
    plt.close()


if __name__ == "__main__":
    run()
