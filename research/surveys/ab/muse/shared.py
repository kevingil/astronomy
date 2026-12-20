"""Coordinate transforms and spatial registration used by both groups."""

from get import read, save, base, cache, fields, bands, inventory, np, WCS, fits
import sys
from scipy.ndimage import gaussian_filter, maximum_filter, shift
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.stats import median_abs_deviation
from functools import lru_cache


def mad(x, axis=None):
    return median_abs_deviation(x, axis=axis, scale="normal", nan_policy="omit")


def openblock(field, j, start):
    p = cache / f"{field}-{j}-{start}.npz"
    with np.load(p) as d:
        return (
            d["wave"],
            d["flux"].astype("f"),
            WCS(fits.Header.fromstring(d["h"].item())).celestial,
        )


def mer(field):
    t = read(
        base
        / "../catalog"
        / ({"ne": "NE", "core": "SW", "act": "ACT"}[field] + "-MER.csv")
    )
    return [a for a in t if a["ra"] and a["dec"]]


def image(f, j):
    v, d, w = openblock(f, j, 7050)
    m = np.nanmedian(d[::4], axis=0)
    return m, w


def filt(m):
    t = np.nan_to_num(m)
    t = gaussian_filter(t, 1) - gaussian_filter(t, 6)
    return np.clip(t / mad(t), -4, 14)


def offset(a, b):
    def loss(p):
        y, x = p
        sl = np.s_[17:-17:2, 17:-17:2]
        v = shift(b, (-y, -x), order=1, prefilter=False)[sl].ravel()
        r = a[sl].ravel()
        return -np.dot(v, r) / np.sqrt(np.dot(v, v) * np.dot(r, r))

    from scipy.signal import correlate

    y, x = (
        np.unravel_index(
            np.argmax(correlate(b, a, mode="full")), tuple(2 * np.array(a.shape) - 1)
        )
        - np.array(a.shape)
        + 1
    )
    if max(abs(y), abs(x)) < 10:
        y, x = min(
            [(j, i) for j in range(-9, 10, 2) for i in range(-9, 10, 2)], key=loss
        )
    res = minimize(loss, [y, x], method="Powell", tol=1e-4)
    return [*res.x[::-1], -res.fun]


def anchor(m, w, field):
    t = mer(field)
    x, y = w.all_world2pix([float(r["ra"]) for r in t], [float(r["dec"]) for r in t], 0)
    u = gaussian_filter(np.nan_to_num(m), 1.1)
    z = u - gaussian_filter(u, 6)
    j, i = np.where((z == maximum_filter(z, size=9)) & (z > 6 * mad(z)))
    keep = (j >= 7) & (i >= 7) & (j < len(u) - 7) & (i < u.shape[1] - 7)
    peaks = []
    for a, b in zip(i[keep], j[keep]):
        Y, X = np.mgrid[-3:4, -3:4]
        weights = z[b + Y, a + X]
        weights = np.maximum(0, weights - np.median(weights))
        if weights.sum() > 0:
            peaks.append(
                [a + np.average(X, weights=weights), b + np.average(Y, weights=weights)]
            )
    p = np.array(peaks)
    q = np.c_[x, y]
    pairs = (q[:, None, :] - p[None, :, :]).reshape(-1, 2)
    pairs = pairs[np.linalg.norm(pairs, axis=1) < 15]
    n = cKDTree(pairs).query_ball_point(pairs, 1.25, return_length=True)
    pivot = pairs[n.argmax()]
    near = cKDTree(q)
    dist, idx = near.query(p + pivot)
    mask = dist < 1.5
    dx, dy = np.median(q[idx[mask]] - p[mask], axis=0)
    scatter = np.median(np.linalg.norm(q[idx[mask]] - p[mask] - [dx, dy], axis=1))
    print("Euclid", len(peaks), mask.sum(), dx, dy, scatter)
    return dict(
        dx=dx, dy=dy, n=mask.sum(), total=len(peaks), median_pixel_error=scatter
    )


def align(f):
    rows = []
    ims = {}
    for j in range(len(inventory(f))):
        m, w = image(f, j)
        pix = w.pixel_scale_matrix * 3600
        if not j:
            ref = filt(m)
            refpix = pix
            w0 = w
        assert np.allclose(pix, refpix, atol=1e-5)
        dx, dy, corr = offset(ref, filt(m)) if j else (0, 0, 1)
        print(f, j, pix.ravel(), dx, dy, corr, flush=True)
        assert corr > 0.7
        rows.append(dict(j=j, x=dx, y=dy, correlation=corr, **anchor(m, w, f)))
        ims[str(j)] = m
    save(f + "-offsets.csv", rows)
    np.savez_compressed(f + "-continuum.npz", **ims, wcs=w0.to_header().tostring())


@lru_cache(None)
def offsets(f):
    rows = read(f + "-offsets.csv")
    return np.array([(float(t["x"]), float(t["y"])) for t in rows])


def position(f, x, y):
    with np.load(f + "-continuum.npz") as d:
        w = WCS(fits.Header.fromstring(d["wcs"].item()))
    t = read(f + "-offsets.csv")[0]
    return w.all_pix2world(x + float(t["dx"]), y + float(t["dy"]), 0)


if __name__ == "__main__":
    align(sys.argv[1])
