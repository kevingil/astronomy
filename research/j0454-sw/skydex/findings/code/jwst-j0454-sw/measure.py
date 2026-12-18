"""Physical scale, aperture flux and spatial extent of the J0454 background candidate."""

import csv, numpy as np
from astropy.cosmology import Planck18
from astropy.io import fits
from astropy.wcs import WCS
from scipy.stats import median_abs_deviation as mad
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)


def save(name, t):
    with open(name + ".csv", "w") as f:
        w = csv.DictWriter(f, t[0])
        w.writeheader()
        w.writerows(t)


d = np.load("J0454.npz")
im = d["a"].astype(float)
lam = d["v"] * 1.0e4
wc = WCS(fits.Header.fromstring(d["h"].item())).celestial
rows = list(csv.DictReader(open("fits.csv")))
zlist = [
    float(t["z"])
    for t in rows
    if t["line"] == "O3" and int(t["exposure"]) and float(t["radius"]) == 1.6
]
z = float(np.median(zlist))
dl = Planck18.luminosity_distance(z).to_value("cm")
kpc = Planck18.kpc_proper_per_arcmin(z).value / 60
f0 = 5008.24 * (1 + z)
y, x = np.indices(im.shape[1:])
r = np.hypot(x - 28, y - 9)
names = {
    "O3": 5008.24,
    "O3b": 4960.295,
    "Ha": 6564.61,
    "Hb": 4862.68,
    "Hg": 4341.68,
    "NeIII3969": 3968.59,
    "O3aur": 4364.44,
    "HeII": 4687.02,
    "NII": 6585.27,
    "SII": 6718.29,
}


def band(center, width=150):
    v = 299792.458 * (lam / center - 1)
    use = abs(v) < width
    cont = (abs(v) > 430) & (abs(v) < 1050)
    tmp = im[use] - np.nanmedian(im[cont], axis=0)
    df = np.abs(np.gradient(2.99792458e18 / lam))[use]
    return np.nanmean(tmp, axis=0), np.sum(tmp * df[:, None, None], axis=0) * abs(
        np.linalg.det(wc.pixel_scale_matrix)
    ) * (np.pi / 180) ** 2 * 10


def aperture(m, rad):
    ap = r <= rad
    sky = (r > 3.5) & (r < 5.5)
    return np.nansum(m[ap] - np.nanmedian(m[sky])), np.isfinite(m[ap]).mean()


def main():
    t = []
    for name, rest in names.items():
        l = rest * (1 + z)
        for width in [150, 100, 200]:
            _, m = band(l, width)
            blank = [
                band(l + i * 6.65, width)[1]
                for i in range(-108, 109, 9)
                if abs(i) > 18
                and lam.min() + 160 < l + i * 6.65 < lam.max() - 160
                and min(abs(l + i * 6.65 - t0 * (1 + z)) for t0 in names.values()) > 90
            ]
            for rad in [1.6, 2.1, 2.6]:
                f, frac = aperture(m, rad)
                c = [aperture(m0, rad)[0] for m0 in blank]
                t.append(
                    dict(
                        line=name,
                        width=width,
                        r=rad,
                        fill=frac,
                        f18=f,
                        n=len(c),
                        background=np.median(c),
                        scatter=mad(c, scale="normal"),
                        luminosity=4 * np.pi * dl**2 * f * 1e-18,
                    )
                )
    save("apertures", t)
    for row in t:
        if row["width"] == 150 and row["r"] == 1.6:
            print(row["line"], row["f18"], row["scatter"], row["luminosity"])
    # Fit Gaussian to central core for relative astrometry only.
    cont = np.nanmedian(im[(lam > 35900) & (lam < 37000)], axis=0)

    def pos(m, x0, y0):
        keep = (np.hypot(x - x0, y - y0) < 2.8) & np.isfinite(m)

        def f(p):
            i, j, b, a, s = p
            return (b + a * np.exp(-0.5 * ((x - i) ** 2 + (y - j) ** 2) / s**2) - m)[
                keep
            ]

        return least_squares(f, [x0, y0, 0, m[y0, x0], 1]).x[:2]

    xp, yp = pos(cont, 22, 25)
    ra0, dec0 = wc.pixel_to_world_values(xp, yp)
    co = []
    for key in ["O3", "O3b", "Ha"]:
        m, _ = band(names[key] * (1 + z))
        a, b = pos(m, 28, 9)
        ra, dec = wc.pixel_to_world_values(a, b)
        e = (ra - ra0) * np.cos(np.deg2rad(dec)) * 3600
        n = (dec - dec0) * 3600
        co.append(
            dict(
                key=key,
                x=a,
                y=b,
                ra=ra,
                dec=dec,
                quasar_ra=ra0,
                quasar_dec=dec0,
                east=e,
                north=n,
                sep=np.hypot(e, n),
            )
        )
    save("centers", co)
    print(co[0])
    p = dict(
        z=z,
        zmin=min(zlist),
        zmax=max(zlist),
        zmad=mad(zlist, scale="normal"),
        age=Planck18.age(z).value,
        lookback=Planck18.lookback_time(z).value,
        scale=kpc,
        luminosity_Gpc=dl / 3.08567758e27,
        comoving_Gpc=Planck18.comoving_distance(z).value / 1e3,
        difference_Mpc=Planck18.comoving_distance(z).value
        - Planck18.comoving_distance(6.0581).value,
    )
    save("scale", [p])
    print(p)


if __name__ == "__main__":
    main()
