"""Dither diagnostic for N002 event files. Run in the directory used for analyze.py."""

from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

grid = (350.338869628, 11.904224314)
obs = [28066, 28067, 28068, 28069, 28070, 30474, 30584, 28071]


def lags(oid, c, raw):
    e, h = fits.getdata(Path(f"acisf{oid}N002_evt2.fits.gz"), "EVENTS", header=True)
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    for attr, prefix in [("crpix", "TCRPX"), ("crval", "TCRVL"), ("cdelt", "TCDLT")]:
        setattr(w.wcs, attr, [h[prefix + str(i)] for i in (11, 12)])
    delta = np.column_stack([e["x"], e["y"]]) - w.all_world2pix([grid], 1)[0]
    chip = np.column_stack([e["chipx"], e["chipy"]]).astype(float)
    frame = e["expno"].astype(int)
    frame -= frame.min()
    n = frame.max() + 1
    same = e["ccd_id"] == c
    ref = same & (np.linalg.norm(delta, axis=1) > 80)
    times, idx, num = np.unique(frame[ref], return_inverse=True, return_counts=True)

    def mean(x):
        return np.column_stack([np.bincount(idx, weights=v) / num for v in x.T])

    def demean(x):
        return x - mean(x)[idx]

    # Remove translations before estimating the common rotation within the visit.
    matrix = np.linalg.lstsq(demean(delta[ref]), demean(chip[ref]), rcond=None)[0]
    resid = chip[ref] - delta[ref] @ matrix
    rms = np.sqrt(np.mean(demean(resid)[num[idx] > 1] ** 2))
    path = np.column_stack([np.interp(np.arange(n), times, v) for v in mean(resid).T])
    rad = 2 / 0.492
    ok = (
        same
        & (e["energy"] >= 500)
        & (e["energy"] <= 7000)
        & np.isin(e["grade"], [0, 2, 3, 4, 6])
    )
    if oid == 30584 and raw:
        from astropy.coordinates import SkyCoord

        sky = SkyCoord(*w.all_pix2world(e["x"][ok], e["y"][ok], 1), unit="deg")
        r = sky.separation(SkyCoord(*grid, unit="deg")).arcsec
        d = sky.separation(SkyCoord(350.33897288, 11.90414128, unit="deg")).arcsec
        for i in np.argsort(r)[:2]:
            print(
                "Oct 22 energy_eV, separation from grid and centroid (arcsec)",
                round(float(e["energy"][ok][i]), 1),
                round(r[i], 5),
                round(d[i], 5),
            )
    # Retain reconstructed subpixel offsets. For lag zero the path cancels exactly.
    pseudo = chip[ok] if raw else delta[ok] @ matrix + path[frame[ok]]
    lo, hi = path.min(axis=0) - rad - 1, path.max(axis=0) + rad + 1
    keep = ((pseudo >= lo) & (pseudo <= hi)).all(axis=1)
    f = frame[ok][keep]
    pixels = pseudo[keep]
    inv = np.linalg.inv(matrix)
    scores = np.zeros(n, dtype=int)
    for t, p in zip(f, pixels):
        d = (p - path) @ inv
        good = np.sum(d * d, axis=1) <= rad**2
        scores[(np.flatnonzero(good) - t) % n] += 1
    if not raw:
        assert scores[0] == sum(np.linalg.norm(delta[ok], axis=1) <= rad)
    print(
        oid,
        "frames",
        n,
        "sampled",
        len(times),
        "rms_px",
        round(rms, 3),
        "real",
        scores[0],
        "lag mean",
        round(scores.mean(), 3),
        "max",
        scores.max(),
        "lags >= real",
        sum(scores >= scores[0]),
    )
    return scores


for raw in [True, False]:
    print("Measured chip pixels" if raw else "Reconstructed subpixel")
    for j, c in enumerate([7, 6]):
        dist = np.ones(1)
        real = 0
        for oid in obs[4 * j : 4 * j + 4]:
            scores = lags(oid, c, raw)
            real += scores[0]
            dist = np.convolve(dist, np.bincount(scores) / len(scores))
        k = np.arange(len(dist))
        print(
            "CCD",
            c,
            "real",
            real,
            "shift mean",
            round(k @ dist, 3),
            "95th and 99th percentiles",
            np.searchsorted(dist.cumsum(), [0.95, 0.99]),
            "fraction >= real",
            dist[real:].sum(),
        )
