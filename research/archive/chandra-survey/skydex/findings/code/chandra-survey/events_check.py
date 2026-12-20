"""Optional raw event replay. Supply a directory containing the ACIS evt2 files
in events.csv. Requires numpy and astropy. Energies are in eV, offsets in arcsec.
"""
import csv
import hashlib
import gzip
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

base = Path(__file__).resolve().parent


def table(name):
    with (base / (name + ".csv")).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


centers = {r["name"]: (float(r["ra"]), float(r["dec"])) for r in table("positions")}
for name, center in centers.items():
    events = []
    for r in table("events"):
        if r["name"] != name:
            continue
        directory = Path(sys.argv[1])
        path = directory / r["filename"]
        if not path.exists():
            path = directory / r["obs"]
        raw = path.read_bytes()
        if raw.startswith(b"\x1f\x8b"):
            raw = gzip.decompress(raw)
        assert hashlib.sha256(raw).hexdigest() == r["sha256"]
        with fits.open(path) as hdus:
            dat = hdus["EVENTS"].data
            hdr = hdus["EVENTS"].header
            assert str(hdr["OBS_ID"]) == r["obs"]
            cols = [dat.columns.names.index(k) + 1 for k in ["x", "y"]]
            wcs = WCS(naxis=2)
            for key, prefix in zip(("crval", "crpix", "ctype", "cdelt"),
                                   ("TCRVL", "TCRPX", "TCTYP", "TCDLT")):
                setattr(wcs.wcs, key, [hdr[prefix + str(c)] for c in cols])
            x, y = wcs.wcs_world2pix(*center, 1)
            mask = ((dat["energy"] >= 500) & (dat["energy"] <= 7000)
                    & np.isin(dat["grade"], [0, 2, 3, 4, 6]))
            east = (x - dat["x"][mask]) * 0.492
            north = (dat["y"][mask] - y) * 0.492
            dist = np.hypot(east, north)
            inner = dist <= 2
            chip = np.array([dat[c][mask][inner] for c in ["chipx", "chipy"]])
            good = np.minimum(chip - 0.5, 1024.5 - chip).min(axis=0) >= 32
            assert inner.sum() == int(r["on"])
            assert good.sum() == int(r["after_edge"])
            assert ((dist > 5) & (dist <= 12)).sum() == int(r["off"])
            events.append(np.stack([east[dist < 20], north[dist < 20]]))
    if not events:
        continue
    east, north = np.concatenate(events, axis=1)
    dist = np.hypot(east, north)
    for lo, hi in [(5, 10), (5, 12), (6, 15)]:
        off = int(((dist > lo) & (dist <= hi)).sum())
        print(name, lo, hi, off, round(4 * off / (hi**2 - lo**2), 2))
    if name == "F13-027":
        keep = np.hypot(east - 5, north + 14) > 2
        print("Events in 5-12 ring after excluding neighbor", ((dist > 5) & (dist <= 12) & keep).sum())
