"""Symmetric blind line search, MFS followup and separately targeted spectrum tests."""

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter

from discover import cache, read, save

C = 299792.458
widths = (1.5, 4, 10)


def robust(a):
    c = np.median(a, axis=-1)
    s = 1.4826 * np.median(abs(a - c[..., None]), axis=-1)
    return c, s


def score(b, good, mask, w):
    smooth = gaussian_filter1d(b, w, axis=0)
    med, s = robust(smooth[:, mask])
    q = (smooth - med[:, None, None]) / s[:, None, None]
    bad = ~good.copy()
    skip = int(4 * w)
    bad[:skip] = True
    bad[-skip:] = True
    # Reject filtered voxels whose kernel touches any flagged channel
    bad |= maximum_filter(~good, size=2 * skip + 1)
    q[bad] = 0
    return q, ~bad, s


def coords(name, h):
    field, window, *target = name.split("-")

    if not target:
        z = next(t for t in read("../../next/alma") if t["target_name"] == field)
        return float(z["s_ra"]) + 0.002, float(z["s_dec"]), 1.30, []
    if target[0] == "candidate":
        z = max(read("broad"), key=lambda t: float(t["score"]))
        return float(z["ra"]), float(z["dec"]), 1.08, []
    z = next(
        t
        for t in read("../webb/predictions")
        if (t["id"] == target[0] or t["id"].endswith("_" + target[0] + ".spec.fits"))
        and t["in_band"] == "True"
    )
    ra, dec = float(z["ra"]), float(z["dec"])
    rest = sorted(
        set(
            float(t["obs_GHz"])
            for t in read("../webb/predictions")
            if t["field"] == field
            and t["in_band"] == "True"
            and np.hypot(ra - float(t["ra"]), dec - float(t["dec"])) < 0.25 / 3600
        )
    )
    return ra, dec, 0.80, rest


def setup(name):
    a, h = fits.getdata(cache / f"{name}.fits", header=True)
    ra, dec, r, priors = coords(name, h)
    w = WCS(h).celestial

    x0, y0 = w.all_world2pix([[ra, dec]], 0)[0]
    f = (h["CRVAL3"] + (np.arange(h["NAXIS3"]) + 1 - h["CRPIX3"]) * h["CDELT3"]) / 1e9
    step = h["CDELT2"] * 3600
    a = a.squeeze()
    nf, ny, nx = a.shape
    a = (
        a[:, : ny // 2 * 2, : nx // 2 * 2]
        .reshape(nf, ny // 2, 2, nx // 2, 2)
        .mean(axis=(2, 4))
    )
    assert np.isfinite(a).all()
    yy, xx = np.indices(a.shape[1:])
    dist = step * np.hypot(2 * xx + 0.5 - x0, 2 * yy + 0.5 - y0)
    assert np.min(dist) < 2 * step
    mask = dist <= r
    a -= np.median(a, axis=0)
    _, noise = robust(a[:, mask])
    good = (noise < 1.5 * np.median(noise)) & (noise > 0.5 * np.median(noise))
    # >0.15 arcsec separation to edge for Gaussian smoothing
    b = gaussian_filter(a, (0, 0.9, 0.9))
    return h, b, f, mask, dist, priors, good


def search(name):
    h, b, f, mask, dist, priors, good = setup(name)
    wcs = WCS(h).celestial
    peaks = []
    stats = []
    for w in widths:
        q, valid, s = score(b, good, mask, w)
        use = valid[:, None, None] & mask[None, :, :]
        if priors:
            # Known positions and redshift priors only, no blind discovery credit
            matched = np.min([C * abs(f / v - 1) for v in priors], axis=0) < 500
            use &= matched[:, None, None] & (dist[None, :, :] < 0.3)
        row = dict(
            name=name,
            sigma=w,
            nchan=len(f),
            flagged=int(sum(~good)),
            searched=int(use[:, 0:, :].any(axis=(1, 2)).sum()),
            voxels=int(use.sum()),
            sigma_uJy=float(np.median(s[valid]) * 1e6),
        )
        for sign, key in [(1, "pos"), (-1, "neg")]:
            z = np.where(use, sign * q, -np.inf)
            if not use.any():
                row[key] = ""
                continue
            row[key] = float(z.max())
            threshold = min(row[key], 4.5)
            for i, y, x in np.argwhere(z >= threshold):
                if z[i, y, x] < np.max(
                    z[
                        max(0, i - int(w)) : i + int(w) + 1,
                        max(0, y - 3) : y + 4,
                        max(0, x - 3) : x + 4,
                    ]
                ):
                    continue
                ra, dec = wcs.all_pix2world([[2 * x + 0.5, 2 * y + 0.5]], 0)[0]
                peaks.append(
                    dict(
                        name=name,
                        score=q[i, y, x],
                        ra=ra,
                        dec=dec,
                        freq=f[i],
                        chan=i,
                        sigma=w,
                        fwhm_kms=2.355 * w * abs(f[1] - f[0]) * C / f[i],
                        offset=dist[y, x],
                        nearest_predicted_GHz=min(priors, key=lambda v: abs(v - f[i]))
                        if priors
                        else "",
                    )
                )
        stats.append(row)
    return peaks, stats


def merge(peaks):
    kept = []
    for p in sorted(peaks, key=lambda z: -abs(z["score"])):
        if any(
            np.sign(q["score"]) == np.sign(p["score"])
            and np.hypot(
                (q["ra"] - p["ra"]) * np.cos(np.radians(p["dec"])), q["dec"] - p["dec"]
            )
            * 3600
            < 0.16
            and abs(q["freq"] / p["freq"] - 1) * C < 300
            for q in kept
        ):
            continue
        kept.append(p)
    return kept


def run(stem):
    rows = []
    summary = []
    for t in read(stem):
        peaks, stats = search(t["name"])
        print(
            t["name"],
            max(x["score"] for x in peaks),
            min(x["score"] for x in peaks),
            flush=True,
        )
        rows.extend(peaks)
        summary.extend(stats)
    save(stem + "-peaks", merge(rows))
    save(stem + "-controls", summary)


if __name__ == "__main__":
    for stem in ("cubes", "candidate", "priors"):
        run(stem)
