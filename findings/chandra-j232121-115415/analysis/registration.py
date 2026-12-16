"""Diagnostic only. Estimate frame shifts without moving the test aperture."""

from search import read, sky, Table, np
from astropy.io import fits
from astropy.coordinates import SkyCoord
import requests, hashlib
from pathlib import Path

file = Path("tractor-3504p120.fits")
if not file.exists():
    response = requests.get(
        "https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/south/tractor/350/tractor-3504p120.fits",
        timeout=90,
    )
    response.raise_for_status()
    file.write_bytes(response.content)
assert (
    hashlib.sha256(file.read_bytes()).hexdigest()
    == "0fc8d4e4fe00c2f2b845eb75de61412ab69f87db6889fd10e23a6746e84521db"
)
t = fits.getdata(file)
opt = SkyCoord(t["ra"], t["dec"], unit="deg")
a = read()
for group in (1, 2):
    residuals = []
    for r in Table.read("peaks.csv"):
        if r["pass"] != "True" or r["adjusted_p2"] * 7 >= 0.001:
            continue
        p = np.array([r["x"], r["y"]])
        b = a[(a[:, 3] == group) & (np.linalg.norm(a[:, :2] - p, axis=1) <= 2)]
        c = SkyCoord(*sky.all_pix2world([b[:, :2].mean(axis=0)], 1)[0], unit="deg")
        j = c.separation(opt).argmin()
        if r["id"] == 8:
            print(group, "target to nearest DR11", c.separation(opt[j]).arcsec)
        if c.separation(opt[j]).arcsec < 1.5 and t["maskbits"][j] == 0:
            residuals.append([ang.arcsec for ang in c.spherical_offsets_to(opt[j])])
    print(
        "Group, N, median east and north offsets in arcseconds",
        group,
        len(residuals),
        np.median(residuals, axis=0),
    )
