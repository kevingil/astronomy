"""Leave one PSF star out, then check both apertures without recentring."""

import os
import sys

sys.path.insert(0, os.getcwd())
import empirical as m
import numpy as np

from fetch import here, save

rows = []
for i, band in enumerate(["f115w", "f200w", "f356w"]):
    name = "jw02078-o003_t004_nircam_clear-" + band
    im, x, y, s, a, b = m.loadband(name)
    r = np.hypot(x, y)
    dy, dx = np.indices(x.shape)
    qy, qx = np.linalg.lstsq(
        np.c_[x.ravel(), y.ravel(), np.ones(x.size)],
        np.c_[dy.ravel(), dx.ravel()],
        rcond=None,
    )[0][-1]
    im -= np.nanmedian(im[(r > 2) & (r < 2.5)])
    core = r < 0.2
    refs = []
    for t in m.read("stars.csv"):
        if t["name"] != name or t["error"]:
            continue
        star = m.template(t, (dx - qx) * s, (dy - qy) * s, s)
        refs.append((t["label"], star * np.sum(im[core]) / np.sum(star[core])))
    for omit in ["none"] + [label for label, _ in refs]:
        diff = im - np.median([v for k, v in refs if k != omit], axis=0)
        for west in [1.705, 1.305]:
            for radius in [0.045, 0.074]:
                vals = [
                    m.contrast(
                        diff,
                        x,
                        y,
                        west * np.cos(t) - 0.061 * np.sin(t),
                        0.061 * np.cos(t) + west * np.sin(t),
                        radius,
                    )
                    for t in np.arange(48) * (2 * np.pi / 48)
                ]
                rows.append(
                    dict(
                        band=band,
                        omit=omit,
                        west=west,
                        radius=radius,
                        contrast=(vals[0] - np.median(vals[1:]))
                        / m.mad(vals[1:], scale="normal"),
                        higher=sum(u >= vals[0] for u in vals[1:]),
                    )
                )
save(here / "continuum.csv", rows)
