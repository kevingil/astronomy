"""Radio checks. Work in Jy/beam. Count overlapping windows once."""

import os
import warnings
from collections import defaultdict

from astropy.wcs import WCS

from fetch import cache, hashlib, here, read, save
from spectra import c, fits, mad, np, z

warnings.filterwarnings("ignore", module="astropy.wcs")
raw = here.parents[2] / "xrayhunt_runs" / "repeat-ifu"
raw = type(raw)(os.getenv("C", raw.parent)) / "repeat-ifu"


def info(path):
    h = fits.getheader(path)
    a = fits.getdata(path).squeeze()
    assert h["BUNIT"].lower() == "jy/beam"
    w = WCS(h).celestial
    y, x = np.indices(a.shape[-2:])
    u, v = w.all_world2pix(36.110621, -47.19149, 0)
    scale = abs(h["CDELT2"]) * 3600
    x = (x - u) * scale
    y = (y - v) * scale
    ra = np.hypot(x, y)
    east, north = w.all_world2pix(36.10992, -47.19147, 0)
    target = tuple(np.rint([north, east]).astype(int))
    return h, a, x, y, ra, target


def coadd(paths, rest):
    pieces = []
    for path in paths:
        h, a, x, y, r, pt = info(path)
        nu = (h["CRVAL3"] + (np.arange(len(a)) + 1 - h["CRPIX3"]) * h["CDELT3"]) / 1e9
        v = c * (1 - nu * (1 + z) / rest)
        off = (abs(v) > 300) & (abs(v) < 650)
        assert off.sum() > 10
        a = a - np.nanmean(a[off], axis=0)
        sel = abs(v) < 150
        pieces.append((v[sel], a[sel]))
    pieces.sort(key=lambda pair: np.mean(pair[0]))
    if len(pieces) > 1:
        mid = (max(pieces[0][0]) + min(pieces[1][0])) / 2
        pieces = [
            (v[sel], b[sel])
            for (v, b), sel in zip(pieces, [pieces[0][0] < mid, pieces[1][0] >= mid])
        ]
    v = np.concatenate([s[0] for s in pieces])
    assert min(v) < -115 and max(v) > 115
    return (
        h,
        np.nanmean(np.concatenate([s[1] for s in pieces]), axis=0) * 300,
        x,
        y,
        r,
        pt,
    )


def check(data, proj, kind):
    h, a, x, y, r, pt = data
    large = "37b0" in proj
    ring = (r > 4) & (r < 11) if large else (r > 1.14) & (r < 2.4)
    rms = mad(a[ring], scale="normal", nan_policy="omit")
    b = a - np.nanmedian(a[ring])
    # Fit quasar plus candidate at known separation, using the ring background and allowing beam overlap.
    pa = np.deg2rad(h["BPA"])

    def beam(dx, dy):
        east = dx - x
        north = y - dy
        return np.exp(
            -4
            * np.log(2)
            * (
                ((east * np.sin(pa) + north * np.cos(pa)) / (3600 * h["BMAJ"])) ** 2
                + ((east * np.cos(pa) - north * np.sin(pa)) / (3600 * h["BMIN"])) ** 2
            )
        )

    q = beam(0, 0)

    def amplitude(u, v):
        m = beam(u, v)
        ok = np.isfinite(a) & ((q > 0.01) | (m > 0.01))
        if np.sum(m[ok]) < 1:
            return np.nan
        return np.linalg.lstsq(np.array([q[ok], m[ok]]).T, b[ok], rcond=None)[0][1]

    diff = amplitude(1.705, 0.061)
    controls = [
        amplitude(r0 * np.cos(t), r0 * np.sin(t))
        for t in np.arange(0, 6.28, 0.09)
        for r0 in ([5, 7, 9] if large else [1.3, 1.7, 2.1])
    ]
    sig = mad(controls, nan_policy="omit", scale="normal")
    err = max(rms, sig)
    return dict(
        project=proj,
        kind=kind,
        beam=h["BMAJ"] * 3600,
        pixel=b[pt],
        rms=rms,
        deblend=diff,
        scatter=sig,
        score=diff / err,
        three_noise=3 * err,
    )


def main():
    rows = []
    groups = defaultdict(list)
    images = defaultdict(list)
    for t in read(here.parents[1] / "repeat-ifu" / "alma-cubes.csv"):
        path = raw / (t["name"] + ".fits")
        assert hashlib.sha256(path.read_bytes()).hexdigest() == t["sha"]
        groups[t["name"].split("-")[0]].append(path)
    for k, paths in groups.items():
        rows.append(check(coadd(paths, 1900.5369), k, "CII"))
    for t in read("mm.csv"):
        path = cache / t["name"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == t["sha256"]
        k = t["name"].split(".")[1].split("A001_")[1]
        if ".cube." in t["name"]:
            rows.append(check(coadd([path], 345.79599), k, "CO32"))
        else:
            h, a, x, y, r, pt = info(path)
            rows.append(
                check((h, a, x, y, r, pt), k, "MFS" + t["name"].split("spw")[1][:2])
            )
            images[k].append((a, x, y, h, pt, r))
    for k, ims in images.items():
        a, x, y, h, pt, r = ims[0]
        if not all(
            u.shape == x.shape and np.allclose(x, u) and np.allclose(y, v)
            for _, u, v, *_ in ims
        ):
            continue
        rows.append(
            check(
                (h, np.median([arr[0] for arr in ims], axis=0), x, y, r, pt),
                k,
                "MFSmedian",
            )
        )
    save("radio.csv", rows)


if __name__ == "__main__":
    main()
