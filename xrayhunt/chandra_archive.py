"""Prepare public, repeated pointings or read a frozen visit manifest."""

import csv
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.time import Time
from scipy.spatial import cKDTree

from . import evidence, tap
from .registry import HEASARC_TAP


def plan(since, until):
    """Select archived ACIS pointings by public date, using a 60 arcsec grouping radius."""
    lo, hi = (float(Time(t, format="iso").mjd) for t in (since, until))
    if hi <= lo:
        raise ValueError("Expected since < until")
    data = tap.run(
        HEASARC_TAP,
        "SELECT obsid,ra,dec,time FROM chanmaster WHERE status = 'archived' "
        "AND detector LIKE 'ACIS%' AND grating = 'NONE' AND exposure > 0 "
        f"AND public_date >= {lo} AND public_date < {hi} ORDER BY time, obsid",
    )
    if not len(data):
        return
    xyz = SkyCoord(
        np.asarray(data["ra"]), np.asarray(data["dec"]), unit="deg"
    ).cartesian.xyz.value.T
    tree = cKDTree(xyz)
    assigned = {}
    for i, r in enumerate(data):
        if i not in assigned:
            for j in tree.query_ball_point(xyz[i], 2 * np.sin(np.radians(60 / 3600) / 2)):
                assigned.setdefault(j, str(int(r["obsid"])))
        yield {"field": assigned[i], "obs": str(int(r["obsid"]))}


def fields(manifest, since, until, offset, limit):
    if offset < 0 or (limit is not None and limit < 1):
        raise ValueError("Invalid field range")
    grouped = defaultdict(list)
    used = set()
    if manifest and not (since or until):
        with Path(manifest).open(newline="") as f:
            rows = list(csv.DictReader(f))
    elif since and until and not manifest and limit:
        rows = plan(since, until)
    else:
        raise ValueError("Supply a manifest or a bounded public date range and limit")
    for r in rows:
        obs = str(int(r["obs"]))
        if not r["field"].strip() or int(obs) <= 0 or obs in used:
            raise ValueError(f"Missing field or invalid/duplicate ObsID {obs}")
        used.add(obs)
        grouped[r["field"]].append(dict(r, obs=obs))
    selected = [v for v in grouped.values() if len(v) >= 3]
    if manifest and (not selected or len(selected) != len(grouped)):
        raise ValueError("Each manifest field requires at least three distinct visits")
    return selected[offset : offset + limit if limit else None]


def fetch(row, images, download):
    obs = row["obs"]
    name = row.get("file")
    url = None
    if download:
        root = f"https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/{obs[-1]}/{obs}/primary/"
        pattern = rf"acisf0*{obs}N[0-9]+_cntr_img2\.fits(?:\.gz)?"
        if not name:
            index = requests.get(root, timeout=30)
            index.raise_for_status()
            matches = set(re.findall(r'href=["\'](' + pattern + r')["\']', index.text))
            if len(matches) != 1:
                raise ValueError(f"Expected one center image for {obs}, got {matches}")
            name = matches.pop()
        if not re.fullmatch(pattern, name):
            raise ValueError("Invalid archive image name")
        url = root + name
        resp = requests.get(url, timeout=90)
        resp.raise_for_status()
        path = evidence.current.get() / "images" / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(resp.content)
    else:
        if not name or Path(name).name != name:
            raise ValueError("Expected local image basename in file column")
        path = Path(images) / name
    digest = evidence.sha256(path)
    if row.get("sha256") and digest != row["sha256"]:
        raise ValueError(f"Checksum mismatch for {obs}")
    return path, {"field": row["field"], "obs": obs, "file": name, "sha256": digest, "url": url}
