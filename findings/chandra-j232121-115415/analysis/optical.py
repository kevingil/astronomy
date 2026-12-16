"""Check for multiband optical peaks near the Chandra position, including field controls."""

from pathlib import Path
import json, hashlib
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from scipy.stats import median_abs_deviation
from astropy.io import fits
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import requests

pos = SkyCoord(350.33897288, 11.90414128, unit="deg")
catalog = {}
for name, entry in json.loads(
    Path(__file__).with_name("images.json").read_text()
).items():
    p = Path(name)
    if not p.exists():
        response = requests.get(entry["url"], timeout=180)
        response.raise_for_status()
        p.write_bytes(response.content)
    b = name.split(".")[3]
    im, h = fits.getdata(p, header=True)
    if hashlib.sha256(im.astype(">f4").tobytes()).hexdigest() != entry[
        "pixel_sha256"
    ] or any(h[k] != v for k, v in entry["wcs"].items()):
        raise ValueError(f"{p} pixels or WCS differ from archive snapshot")
    w = WCS(h).celestial
    scale = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600
    x, y = w.world_to_pixel(pos)
    yy, xx = np.indices(im.shape)
    radius = np.hypot(xx - x, yy - y) * scale
    # Common bandpass filter. Broad Gaussian subtracts local sky.
    sig = gaussian_filter(im, 0.34 / scale) - gaussian_filter(im, 1.5 / scale)
    bg = sig[(radius > 10) & (radius <= 140)]
    z = (sig - np.nanmedian(bg)) / median_abs_deviation(
        bg, scale="normal", nan_policy="omit"
    )
    clean = maximum_filter(~np.isfinite(z), size=7) == 0
    print(
        b,
        "valid fraction",
        round(float(clean[(radius > 10) & (radius <= 140)].mean()), 5),
    )
    iy, ix = np.where(
        (maximum_filter(z, size=7) == z) & (z >= 5) & (radius < 145) & clean
    )

    # Subpixel coordinates from 1D parabolas through three samples.
    def refine(a, c, d):
        den = 2 * (a + d - 2 * c)
        return np.divide(a - d, den, out=np.zeros_like(den), where=den != 0)

    xc = ix + refine(z[iy, ix - 1], z[iy, ix], z[iy, ix + 1])
    yc = iy + refine(z[iy - 1, ix], z[iy, ix], z[iy + 1, ix])
    sky = w.pixel_to_world(xc, yc)
    offsets = np.column_stack([a.arcsec for a in pos.spherical_offsets_to(sky)])
    catalog[b] = offsets
    j = sky.separation(pos).argmin()
    print(
        b,
        "nearest EN arcsec",
        offsets[j].round(3),
        "peak/scatter",
        round(float(z[iy[j], ix[j]]), 2),
        "within 2 arcsec",
        sum(sky.separation(pos).arcsec <= 2),
    )
r = catalog["R"]
good = np.logical_and.reduce([cKDTree(catalog[b]).query(r)[0] <= 0.4 for b in "GI"])
print(
    "Nearest r within matched sample:",
    r[good][np.linalg.norm(r[good], axis=1).argmin()],
)
x, y = np.mgrid[-140:140.01:0.5, -140:140.01:0.5]
d = np.hypot(x, y)
ctrl = np.column_stack([a[(d > 10) & (d <= 140)] for a in (x, y)])
for label, p in [("r", r), ("gri", r[good])]:
    norms = np.linalg.norm(p, axis=1)
    print(label, "peaks in comparison annulus", sum((norms > 10) & (norms <= 140)))
    dist = cKDTree(p).query(ctrl)[0]
    for limit in [0.5, 1.11, 2]:
        print(
            limit,
            sum(dist <= limit),
            len(ctrl),
            round(np.mean(dist <= limit) * 100, 3),
            "%",
        )
