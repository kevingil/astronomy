"""Run with CIAO 4.19 and Astropy in a scratch directory after analyze.py."""

import subprocess
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord

visits = [28066, 28067, 28068, 28069, 28070, 30474, 30584, 28071]
target = SkyCoord(350.33897288, 11.90414128, unit="deg")


def run(group, shift, pattern):
    tag = f"w{group}_{int(2 * shift)}"
    grid = WCS(naxis=2)
    grid.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    grid.wcs.crval = [350.345, 11.922]
    grid.wcs.crpix = [256.5 + shift] * 2
    grid.wcs.cdelt = np.array([-0.492, 0.492]) / 3600
    counts = np.zeros((512, 512), dtype=np.int32)
    exposure = 0
    for obs in visits[group * 4 : group * 4 + 4]:
        path = Path(pattern.format(obs))
        d, h = fits.getdata(path, "EVENTS", header=True)
        exposure += h["EXPOSURE"]
        ok = (
            (d["energy"] >= 500)
            & (d["energy"] <= 7000)
            & np.isin(d["grade"], [0, 2, 3, 4, 6])
        )
        w = WCS(naxis=2)
        w.wcs.ctype = grid.wcs.ctype
        assert [h[f"TTYPE{i}"].upper() for i in [11, 12]] == ["X", "Y"]
        w.wcs.crpix = [h[f"TCRPX{i}"] for i in [11, 12]]
        w.wcs.crval = [h[f"TCRVL{i}"] for i in [11, 12]]
        w.wcs.cdelt = [h[f"TCDLT{i}"] for i in [11, 12]]
        xy = grid.all_world2pix(
            w.all_pix2world(np.column_stack([d["x"][ok], d["y"][ok]]), 1), 0
        )
        counts += np.histogram2d(*xy.T, bins=np.arange(513) - 0.5)[0].T.astype("i4")
    header = grid.to_header()
    for k in ["TELESCOP", "INSTRUME", "DETNAM"]:
        header[k] = h[k]
    header["EXPOSURE"] = exposure
    fits.writeto(tag + ".fits", counts, header, overwrite=True)
    subprocess.run(
        [
            "wavdetect",
            f"infile={tag}.fits",
            f"outfile={tag}.src",
            f"scellfile={tag}.cell",
            f"imagefile={tag}.im",
            f"defnbkgfile={tag}.bg",
            "scales=1 2 4 8",
            "sigthresh=1e-6",
            "psffile=NONE",
            "expfile=NONE",
            "clobber=yes",
            "mode=h",
        ],
        check=True,
    )
    t = fits.getdata(tag + ".src", 1)
    c = SkyCoord(t["RA"], t["DEC"], unit="deg")
    sep = target.separation(c).arcsec
    print(tag, counts.sum(), "events", len(t), "detections")
    for i in np.argsort(sep):
        if sep[i] < 15 or i == sep.argmin():
            print(
                f" {c[i].ra.deg:.7f} {c[i].dec.deg:+.7f}  offset {sep[i]:.3f} arcsec  net {t['NET_COUNTS'][i]:.1f}"
            )


if __name__ == "__main__":
    for shift in (0, 0.5):
        for group in (0, 1):
            run(
                group,
                shift,
                sys.argv[1] if len(sys.argv) > 1 else "acisf{}N002_evt2.fits.gz",
            )
