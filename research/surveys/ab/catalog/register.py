"""Match ten visible landmarks in Euclid Q1 Fig. 8b to DR1, independently of peak 190."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from scipy.ndimage import gaussian_filter

# pdftoppm -f 10 -l 10 -r 180 -singlefile -png 2503.15330.pdf q1
# convert q1.png -crop 543x505+267+801 +repage b.png
# (pixel x, y) in b.png, origin top-left, x to the right, y down
xy = np.array(
    [
        (377, 319),
        (63, 320),
        (284, 125),
        (373, 202),
        (500, 441),
        (329, 379),
        (270, 283),
        (156, 52),
        (359, 249),
        (465, 198),
    ]
)
m, h = fits.getdata(cache / "SW-VIS.fits", header=True)
q = gaussian_filter(m, 1)
w = WCS(h)
x, y = w.all_world2pix([[62.7956728, -48.32760431]], 0)[0]
uv = []
for a, b in xy:
    i, j = round(x + (a - 377) / 1.64), round(y - (b - 319) / 1.64)
    r, s = max(0, j - 10), max(0, i - 10)
    k, l = np.unravel_index(
        q[r : j + 11, s : i + 11].argmax(), q[r : j + 11, s : i + 11].shape
    )
    uv.append([l + s, k + r])


def fit(xy):
    return np.c_[xy, np.ones(len(xy))]


C = np.linalg.lstsq(fit(uv), xy, rcond=None)[0]
d = np.linalg.norm(fit(uv) @ C - xy, axis=1)
print("Residuals in figure pixels", d, "RMS", np.mean(d**2) ** 0.5)
out = []
for t in read("../muse/core-trials"):
    if int(t["id"]) not in (186, 187, 188, 189, 190):
        continue
    p = w.all_world2pix([[float(t["ra"]), float(t["dec"])]], 0)
    i, j = (fit(p) @ C)[0]
    out.append(
        dict(
            trial=t["id"],
            fig_x=round(i, 1),
            fig_y=round(j, 1),
            to_label_tip_arcsec=round(np.hypot(i - 428, j - 226) / 16.2, 2),
            to_peak_arcsec=round(np.hypot(i - 435, j - 260) / 16.2, 2),
        )
    )
save("registration", out)
