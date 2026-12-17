"""Forward check of the fixed models in lens_cases.csv. No optimization on test nights."""

import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, shift
from astropy.cosmology import Planck18
from archive import read, hashlib, fits, WCS


def oxygen(cache):
    blocks = []
    wavelength = []
    psf = []
    for j, row in enumerate(read("alignment.csv")):
        key = f"{j}-O2"
        with fits.open(cache / (key + ".fits")) as hd:
            flux = hd["DATA"].data
            assert hashlib.sha256(flux.tobytes()).hexdigest() == next(
                t["science_sha"] for t in read("inputs.csv") if t["key"] == key
            )
            w = (
                WCS(hd["DATA"].header).spectral.pixel_to_world_values(
                    np.arange(len(flux))
                )
                * 1e10
            )
            wavelength.append(w)
            if j < 2:
                continue
            psf.append(hd[0].header["ESO TEL IA FWHM"])
            delta = w - 7163.6
            side = (abs(delta) > 11) & (abs(delta) < 36)
            keep = abs(delta) < 10
            design = np.column_stack((np.ones(len(w)), delta))
            cont = (
                design[keep]
                @ np.linalg.pinv(design[side])
                @ flux[side].reshape(side.sum(), -1)
            )
            d = flux[keep].astype(float) - cont.reshape(flux[keep].shape)
            moved = shift(
                d,
                (0, -float(row["y"]), -float(row["x"])),
                order=1,
                prefilter=False,
                cval=np.nan,
            )
            blocks.append(moved[:, 60:150, 94:181])
    wave = np.mean(wavelength, axis=0)
    return (
        wave[abs(wave - 7163.6) < 10],
        np.mean(blocks, axis=0),
        np.sqrt(np.mean(np.square(psf))) / 0.2 / 2.35482,
    )


def ray(p, x, y):
    if len(p) == 0:
        return x, y
    b, t, core, e, h, cx, cy, g, k, gal, sat = p
    i = x - cx
    j = y - cy
    m = (1 - e) * i - h * j
    n = (1 + e) * j - h * i
    amp = b / 7.5 * ((7.5**2 + core**2) / (core**2 + i * m + j * n)) ** (0.5 * t)
    c = gal / np.sqrt(x * x + y * y + 0.09**2)
    u = amp * m + g * x + k * y + c * x
    v = amp * n + k * x - g * y + c * y
    for a, d, rel in [
        (-3.17, -3.96, 1.0),
        (-0.60, 7.17, 1.0),
        (-7.03, 2.36, 0.7),
        (5.19, 7.23, 0.65),
    ]:
        scale = sat * rel / np.sqrt((x - a) ** 2 + (y - d) ** 2 + 0.15**2)
        u += scale * (x - a)
        v += scale * (y - d)
    eff = lambda z: (
        Planck18.angular_diameter_distance(0.424, z)
        / Planck18.angular_diameter_distance(z)
    )
    f = (eff(0.9219) / eff(1.771)).value
    return x - f * u, y - f * v


def predict(row, x, y, w, seeing):
    parse = lambda key: np.fromstring(row[key], sep=" ")
    u, v = ray(parse("mass"), x, y)
    components = []
    for height, cx, cy, sx, sy, shear in parse("light").reshape(-1, 6):
        a = (u - cx) / sx
        components.append(
            height * np.exp(-0.5 * (a**2 + ((v - cy) / sy - shear * a) ** 2))
        )
    fields = parse("velocity").reshape(-1, 7)
    model = 0.0
    for i, (v0, vmax, angle, cx, cy, core, q) in enumerate(fields):
        s = np.sin(angle)
        c = np.cos(angle)
        t = c * (u - cx) + s * (v - cy)
        r = c * (v - cy) - s * (u - cx)
        vel = v0 + vmax * t / np.sqrt(t**2 + (r / q) ** 2 + core**2)
        centers = (1 + vel / 299792.458) * 1.9219 / 1.0002756
        g = lambda lam: np.exp(-0.5 * ((w[:, None, None] - lam * centers) / 1.1) ** 2)
        profile = g(3727.092) + 1.35 * g(3729.875)
        model = model + sum(components[i :: len(fields)]) * profile / profile.sum(0)
    return gaussian_filter(model, (0, seeing, seeing))


if __name__ == "__main__":
    w, data, s = oxygen(Path(sys.argv[1]))
    y, x = np.mgrid[60:150, 94:181]
    x = (x - 132) * 0.2 - 1.0866022
    y = (y - 97) * 0.2 - 1.000746
    area = np.hypot(x, y) < 7.7
    for row in read("lens_cases.csv"):
        err = predict(row, x, y, w, s) - data
        rms = np.sqrt(np.mean(err[:, area] ** 2))
        print(row["model"], row["bcg"], round(rms, 3))
        assert abs(float(row["spec"]) - rms) < 0.0006
