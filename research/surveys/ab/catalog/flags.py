"""Summarize native VIS flag bit patterns."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np


def check():
    out = []
    for f, prefix in [("core", "SW-"), ("ne", "")]:
        m, h = fits.getdata(cache / (prefix + "FLAG.fits"), header=True)
        w = WCS(h)
        assert h["COMBINET"] == "OR"
        py, px = np.indices(m.shape)
        for t in read("../muse/" + f + "-trials"):
            if int(t["id"]) not in (
                [186, 187, 188, 189, 190]
                if f == "core"
                else [14, 223, 224, 226, 236, 250]
            ):
                continue
            x, y = w.all_world2pix([[float(t["ra"]), float(t["dec"])]], 0)[0]
            q = m[np.hypot(px - x, py - y) <= 5]
            out.append(
                dict(
                    trial=f + t["id"],
                    n=len(q),
                    nonzero=np.count_nonzero(q),
                    flag_values=" ".join(map(str, np.unique(q))),
                )
            )
    save("flags", out)


if __name__ == "__main__":
    check()
