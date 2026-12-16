"""Audit original peaks against the LSXPS snapshot and independent energy bands."""

from pathlib import Path
import csv
import hashlib
import sys

import numpy as np
from astropy.coordinates import SkyCoord
from astropy.table import Table
from scipy.stats import binom
from search import center, read, sky

a = read()
peaks = Table.read("peaks.csv", format="ascii.csv")
positions = SkyCoord(peaks["ra"], peaks["dec"], unit="deg")
source = peaks[7]
assert source["id"] == 8 and (source["x"], source["y"]) == (-31, -137)
rad = np.hypot(a[:, 0] - source["x"], a[:, 1] - source["y"])
on = rad <= 2
off = (rad > 6) & (rad <= 15)
for half in (1, 2):
    h = a[:, 3] == half
    for label, cut in [("soft", a[:, 4] <= 2000), ("hard", a[:, 4] > 2000)]:
        sel = h & cut
        n, m = np.count_nonzero(sel & on), np.count_nonzero(sel & off)
        adj = min(1, 4 * binom.sf(n - 1, n + m, 8 / 197))
        print(
            "half",
            half,
            label,
            "on",
            n,
            "off",
            m,
            "nominal background",
            round(4 * m / 189, 3),
            "4x conditional tail",
            f"{adj:.4g}",
        )
print("Pointing center (known before search) in original grid, counts by visit")
for oid in np.unique(a[:, 2]):
    b = a[a[:, 2] == oid, :2]
    print(int(oid), np.count_nonzero(np.linalg.norm(b, axis=1) <= 2))
# Default to the four fields from the saved public Swift subset. Passing a
# full snapshot path regenerates the comparison from the entire catalog.
if len(sys.argv) == 1:
    sub = Table.read(Path(__file__).with_name("swift-field.csv"), format="ascii.csv")
else:
    path = Path(sys.argv[1])
    if not path.exists():
        if path != Path("LSXPS_Sources.csv"):
            raise FileNotFoundError(path)
        from catalogs import swift

        swift()
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print("LSXPS snapshot", digest)
    if digest != "d876d6c566dd7f9be9bc49f6020033509dbb813dd7930790c8967a8b46cf29d9":
        print("Catalog has changed. Compare with the supplied local subset.")
    with path.open() as f:
        t = csv.reader(f)
        names = next(t)[1:5]
        assert names == ["IAUName", "RA", "Decl", "Err90"]
        near = [
            (r[1], float(r[2]), float(r[3]), float(r[4]))
            for r in t
            if abs(float(r[2]) - center[0]) < 0.11
            and abs(float(r[3]) - center[1]) < 0.11
        ]
    sub = Table(rows=near, names=names)
    coords = SkyCoord(sub["RA"], sub["Decl"], unit="deg")
    inside = coords.separation(SkyCoord(*center, unit="deg")).arcsec <= 300
    sub = sub[inside]
    sub.write("swift-recheck.csv", format="ascii.csv", overwrite=True)
coords = SkyCoord(sub["RA"], sub["Decl"], unit="deg")
for c, row in zip(coords, sub):
    d = c.separation(positions).arcsec
    ids = np.flatnonzero(d <= row["Err90"] + 2)
    print(
        row["IAUName"],
        "err90",
        row["Err90"],
        "nearest",
        round(d.min(), 2),
        "matches",
        len(ids),
    )
    for i in ids:
        p = peaks[i]
        print(
            " peak",
            p["id"],
            "counts",
            p["d_on"],
            p["v_on"],
            "passes field",
            p["pass"],
            "passes 7 fields",
            bool(str(p["pass"]) == "True" and p["adjusted_p2"] * 7 < 0.001),
        )
