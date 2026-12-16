"""Joint translation check, keeping both X-ray positions linked on a common sky."""

import numpy as np
from scipy.spatial import cKDTree
from astropy.coordinates import SkyCoord
from search import read, sky
from optical import pos, r, good, ctrl

a = read()
sel = np.linalg.norm(a[:, :2] - [-31, -137], axis=1) <= 2
xy = [np.mean(a[sel & (a[:, 3] == g), :2], axis=0) for g in [1, 2]]
p = SkyCoord(sky.all_pix2world(xy, 1), unit="deg")
offsets = np.column_stack([z.arcsec for z in pos.spherical_offsets_to(p)])
peaks = r[good]
print("Both X-ray offsets (east,north) in arcsec", offsets)
tree = cKDTree(peaks)
common = np.vstack([[0.0, 0.0], ctrl])
dist, ids = tree.query(common[:, None, :] + offsets[None, :, :], k=2)
print("Distances to first two optical candidates (arcsec)", dist[0])
print("Nearest r positions relative to combined X-ray centroid", peaks[ids[0, :, 0]])
for radius in [0.5, 1.11, 2]:
    accepted = (
        (ids[:, 0, 0] == ids[:, 1, 0])
        & (dist[:, :, 0].max(axis=1) <= radius)
        & (dist[:, :, 1].min(axis=1) > radius)
    )
    print(
        radius,
        "arcsec, same unique match",
        accepted[0],
        "controls",
        sum(accepted[1:]),
        len(ctrl),
        "area fraction",
        accepted[1:].mean(),
    )
