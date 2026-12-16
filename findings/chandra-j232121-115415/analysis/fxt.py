"""Optional independent aperture check for Einstein Probe observation 06800000028."""

import csv
import hashlib
import json
import requests
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from scipy.stats import binom, chi2

T = np.array([350.33897288, 11.90414128])
Q = np.array([350.347754168, 11.942233333])
peaks = np.genfromtxt(Path(__file__).with_name("peaks.csv"), delimiter=",", names=True)
pos = np.c_[peaks["ra"], peaks["dec"]]
pix = 9.66866278575


def xy(a):
    return (a - T) * [3600 * np.cos(np.deg2rad(T[1])), 3600]


def get(m):
    file = Path(f"fxt_{m}_06800000028_ff_01_po_cl_3ac.fits")
    ev, h = fits.getdata(file, 1, header=True)
    tm = fits.getdata(file, 2)
    im, hh = fits.getdata(Path(f"fxt_{m}_06800000028_ff_01_po_3ac.img"), 0, header=True)
    w = WCS(hh, naxis=2)
    p = w.all_world2pix(T[None, :], 1)[0]
    keep = (ev["PI"] >= hh["CHANMIN"]) & (ev["PI"] <= hh["CHANMAX"])
    raw = np.histogram2d(ev["Y"][keep], ev["X"][keep], bins=np.arange(0.5, 601.5))[0]
    print("module", m, "image match", abs(raw - im).sum(), p, h["EXPOSURE"])
    assert np.array_equal(raw, im)
    valid = np.zeros(len(ev), dtype=bool)
    for lo, hi in tm:
        valid |= (ev["TIME"] >= lo) & (ev["TIME"] <= hi)
    print("outside GTI", sum(~valid))
    assert np.all(ev["FLAG"] == 0)
    ev = ev[valid]
    sky = w.all_pix2world(np.c_[ev["X"], ev["Y"]], 1)
    off = xy(sky)
    xps = []
    for nov in range(2):
        ex, he = fits.getdata(
            Path(
                f"fxt_{m}_06800000028_ff_01_po_"
                + ("3ac.expo" if nov == 0 else "3ac-without_vign.expo")
            ),
            0,
            header=True,
        )
        assert np.max(abs(WCS(he, naxis=2).all_world2pix(T[None, :], 1) - p)) < 0.001
        xps.append(ex)
    return ev, off, xps, w


def measure(obs, center, r, band=(0.5, 7), nov=0, mask=False):
    ev, off, ex, w = obs
    distances = np.linalg.norm(off - center, axis=1)
    good = (ev["ENG"] >= band[0]) & (ev["ENG"] <= band[1])
    on = (distances <= r) & good
    bg = (distances >= 60) & (distances < 105) & good
    axis = np.arange(-105.0, 105.0, 1.0) + 0.5
    samples = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    radii = np.linalg.norm(samples, axis=1)
    approx = center + samples
    xx = w.all_world2pix(T + approx / [3600 * np.cos(np.deg2rad(T[1])), 3600], 0)
    val = map_coordinates(ex[nov], xx[:, ::-1].T, order=0)
    border = (radii >= 60) & (radii < 105)
    if mask:
        tree = cKDTree(xy(pos))
        bg &= tree.query(off)[0] > 32
        border &= tree.query(approx)[0] > 32
    return np.array([on.sum(), bg.sum(), val[radii <= r].sum(), val[border].sum()])


def row(res, r):
    n, k, a, b = res
    alpha = a / b
    return [
        int(n),
        int(k),
        a / (np.pi * r * r),
        alpha,
        alpha * k,
        n - alpha * k,
        binom.sf(n - 1, n + k, a / (a + b)),
        0.5 * chi2.ppf(0.95, 2 * (n + 1)),
    ]


if __name__ == "__main__":
    files = json.loads(Path(__file__).with_name("fxt-files.json").read_text())
    for name, digest in files.items():
        path = Path(name)
        if not path.exists():
            response = requests.get(
                "https://emds.esac.esa.int/service/data",
                params={
                    "retrieval_type": "PRODUCT",
                    "QUERY": "SELECT filepath,filename from einsteinprobe.fxt_product WHERE filename='"
                    + name
                    + "'",
                },
                timeout=90,
            )
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != digest:
                raise ValueError(name)
            path.write_bytes(response.content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(name)
    obs = {m: get(m) for m in "ab"}
    with open("photometry.csv", "w") as fp:
        w = csv.writer(fp)
        w.writerow(
            [
                "source",
                "radius",
                "low",
                "high",
                "mode",
                "module",
                "on",
                "off",
                "meanexp_s",
                "alpha",
                "background",
                "net",
                "p",
                "upper95_all_counts",
            ]
        )
        for center, r, band, tag, opt in [
            (T, 30, (0.5, 7), "main", {}),
            (T, 50, (0.5, 7), "wide", {}),
            (T, 30, (0.5, 7), "no_vign", {"nov": 1}),
            (T, 30, (0.5, 7), "masked", {"mask": True}),
            (T, 30, (0.5, 2), "soft", {}),
            (T, 30, (2, 7), "hard", {}),
            (T, 30, (0.3, 10), "full", {}),
            (Q, 30, (0.5, 7), "transient", {}),
        ] + [
            (pos[i], 30, (0.5, 7), "control" + str(i + 1), {}) for i in [0, 2, 3, 4, 12]
        ]:
            data = {m: measure(o, xy(center), r, band, **opt) for m, o in obs.items()}
            data["ab"] = sum(data.values())
            for module, values in data.items():
                w.writerow(
                    [
                        "J232121" if np.array_equal(center, T) else tag,
                        r,
                        *band,
                        tag,
                        module,
                        *row(values, r),
                    ]
                )
    print("Chandra candidates nearby")
    for i, d in enumerate(np.linalg.norm(xy(pos), axis=1)):
        if d < 150:
            print(i + 1, round(d, 1), peaks["d_on"][i], peaks["v_on"][i])
