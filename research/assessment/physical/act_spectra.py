"""ACT. Search for light from stars at two positions and for gas at predicted counterimages."""

from continuum import act, cache, fits, csv, hashlib
from astropy.wcs import WCS
from astropy.cosmology import Planck18
from scipy.stats import median_abs_deviation as mad
import os, sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(act))
from measure import read, center
from archive import write

origin = np.array([111.316, 118.462])
data = Path(os.environ["ACT"])
spots = {
    "gas": (0.0, 0.0),
    "peak": (-0.263, 0.550),
    "arc_east": (-2.25, 1.20),
    "arc_west": (1.43, 0.45),
}


def aperture(a, x, y, r, sky):
    core = r <= 0.5
    f = np.nanmean(a[:, core], axis=1)
    if sky:
        f -= np.nanmean(a[:, (r > sky) & (r < sky + 0.45)], axis=1)
    return f


def absorb(w, f, lam):
    # Ca K,H at 3933.66/3968.47 A (rest air). H can blend with Balmer and [Ne III].
    def signal(c):
        d = w - c
        ok = (abs(d) > 6) & (abs(d) < 13)
        return np.median(f[ok]) - np.mean(f[abs(d) < 3.5])

    values = [signal(lam + o) for o in np.r_[-52:-12:2, 14:54:2]]
    return (signal(lam) - np.median(values)) / mad(values, scale="normal")


stellar = []
for j, q in enumerate(read("alignment.csv")):
    p = origin + np.array([float(q[k]) for k in ["x", "y"]])
    with (
        fits.open(data / f"{j}-O3.fits") as hd,
        fits.open(cache / f"{j}-break.fits") as h,
    ):
        a = h["DATA"].data
        assert (
            hashlib.sha256(a.tobytes()).hexdigest()
            == list(csv.DictReader(open("continuum.csv")))[j]["sha"]
        )
        ref = WCS(hd["DATA"].header).celestial
        wcs = WCS(h["DATA"].header)
        cx, cy = wcs.celestial.all_world2pix(ref.all_pix2world([p], 0), 0)[0]
        assert 12 < cx < 118 and 12 < cy < 118
        w = wcs.spectral.pixel_to_world_values(np.arange(len(a))) * 1e10
        y, x = np.indices(a.shape[1:])
        for name, (u, v) in spots.items():
            r = np.hypot((x - cx) * 0.2 - u, (y - cy) * 0.2 - v)
            for ann in [0.8, 1.2]:
                f = aperture(a, x, y, r, ann)

                # Dn4000 bands in F_nu. Exclude strong telluric B-band, compare masked/unmasked.
                def band(start, stop, mask=False):
                    take = (w >= start * 1.71085) & (w < stop * 1.71085)
                    if mask:
                        take &= (w < 6860) | (w > 6950)
                    return np.median(f[take] * (w[take] / 6800) ** 2)

                blue = band(3850, 3950)
                red = band(4000, 4100)
                clean = band(4000, 4100, True)
                ka, ha = [absorb(w, f, z * 1.71085) for z in [3933.66, 3968.47]]
                stellar.append(
                    dict(
                        product=j,
                        site=name,
                        ann=ann,
                        blue=blue,
                        red=red,
                        red_masked=clean,
                        CaK=ka,
                        CaH=ha,
                    )
                )
write("stellar.csv", stellar)
# Singular isothermal sphere. Explore both inner and outer image interpretations.
geom = []


def add(label, u, v, **kw):
    geom.append(dict(name=label, west=u, north=v, **kw))


for name, (u, v) in spots.items():
    add(name, u, v)
for label, ra, dec in [
    ("6dF", 63.5499166667, -46.2083055556),
    ("2dF", 63.5494583333, -46.2091944444),
]:
    lens = np.array(
        [
            (63.547706 - ra) * 3600 * np.cos(np.deg2rad(46.20719)),
            (dec + 46.20719) * 3600,
        ]
    )
    radius = np.linalg.norm(lens)
    for sigma in np.arange(300, 801, 10):
        theta = (
            4
            * np.pi
            * (sigma / 299792.458) ** 2
            * (
                Planck18.angular_diameter_distance(0.1898, 0.71085)
                / Planck18.angular_diameter_distance(0.71085)
            ).value
            * 206264.806
        )
        if 2 * theta <= radius:
            continue
        add(
            f"{label}-{sigma}",
            *(lens * 2 * theta / radius),
            theta=theta,
            ratio=abs(2 * theta - radius) / radius,
        )
for row in geom:
    for key in ("theta", "ratio"):
        row.setdefault(key, "")
write("act_geometry.csv", geom)
observed = []
for t in read("inputs.csv"):
    j, k = t["key"].split("-")
    if k not in ("O3", "weak"):
        continue
    q = read("alignment.csv")[int(j)]
    with fits.open(data / (t["key"] + ".fits")) as hd:
        a = hd["DATA"].data
        assert hashlib.sha256(a.tobytes()).hexdigest() == t["science_sha"]
        y, x = np.indices(a.shape[1:])
        x = (x - origin[0] - float(q["x"])) * 0.2
        y = (y - origin[1] - float(q["y"])) * 0.2
        w = float(t["start"]) + np.arange(len(a)) * 1.25 - center(k)
        side = (abs(w) > 10) & (abs(w) < 42)
        kernel = np.exp(
            -0.5 * ((w - np.r_[0, -42:-10:2, 12:44:2][:, None]) / 1.35) ** 2
        )
        kernel /= np.sum(kernel**2, axis=1)[:, None]
        for site in geom:
            r = np.hypot(x - site["west"], y - site["north"])
            core = a[:, r <= 0.5]
            good = np.isfinite(core).all(0)
            if good.sum() < 16:
                continue
            f = core[:, good].mean(1)
            response = kernel @ (f - np.polyval(np.polyfit(w[side], f[side], 1), w))
            amp = response[0] - np.median(response[1:])
            noise = mad(response[1:], scale="normal")
            observed.append(
                dict(
                    site=site["name"],
                    product=j,
                    band=k,
                    amplitude=amp,
                    scatter=noise,
                    contrast=amp / noise,
                )
            )
write("act_images.csv", observed)
print("predictions", len(geom) - 4)
for n in set(t["site"] for t in observed):
    lines = [
        [v["contrast"] for v in observed if v["band"] == k and v["site"] == n]
        for k in ("O3", "weak")
    ]
    if all(lines) and (n in spots or np.median(lines[0]) > 2):
        print(n, np.round(lines, 1))
