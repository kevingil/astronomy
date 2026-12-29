"""Symmetric selection using the original discovery blocks only."""

from shared import *
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import time


def parts(f, phase):
    return (
        ([0] if f == "act" else [0, 1])
        if phase == 0
        else list(range(1 if f == "act" else 2, len(inventory(f))))
    )


def region(w, f):
    ra, dec, _ = fields[f]
    return w.all_world2pix(ra, dec, 0)


def filterblock(f, j, k):
    v, a, w = openblock(f, j, k)
    dx, dy = offsets(f)[j]
    assert np.allclose(abs(np.diff(v)), 1.25)
    inside = np.isfinite(a)
    a[~inside] = 0
    a = gaussian_filter(a, (1, 1.6, 1.6), truncate=3)
    weight = gaussian_filter(inside.astype("f"), (1, 1.6, 1.6), truncate=3)
    # adjacent red and blue continuum, ±10 to ±25 Angstrom
    sm = uniform_filter1d(a, 11, axis=0)
    a -= 0.5 * (np.roll(sm, 14, axis=0) + np.roll(sm, -14, axis=0))
    a[weight < 0.98] = np.nan
    if j:
        a = shift(a, (0, -dy, -dx), order=1, prefilter=False, cval=np.nan)
    a -= np.nanmedian(a[:, ::3, ::3], axis=(1, 2))[:, None, None]
    u = a[:, ::2, ::2]
    s = np.nanmedian(abs(u), axis=(1, 2)) * 1.4826
    baseline = np.nanmedian(s[s > 0])
    valid = (s > baseline * 0.12) & (s < baseline * 6)
    a /= np.maximum(s, baseline * 0.7)[:, None, None]
    a[~valid] = np.nan
    return a, v, w


def scan(f, k):
    ids = parts(f, 0)
    a, v, w = filterblock(f, ids[0], k)
    for j in ids[1:]:
        b, u, _ = filterblock(f, j, k)
        assert np.allclose(v, u, atol=0.15, rtol=0)
        a += b
        del b
    cx, cy = region(w, f)
    yy, xx = np.indices(a.shape[1:])
    inside = np.hypot(xx - cx, yy - cy) <= 85
    mask = (v >= k) & (v < k + 750) & ((v < 5778) | (v > 5990))
    a = a[mask]
    v = v[mask]
    b = a[:, inside]
    ok = np.isfinite(b)
    # Normalize each wavelength and suppress regions of high local continuum residual
    s = np.nanmedian(abs(b[:, ::3]), axis=1) * 1.4826
    local = np.nanmedian(abs(b), axis=0) * 1.4826
    b /= np.maximum(s[:, None], local[None, :])
    scores = np.zeros_like(a)
    scores[:, inside] = np.nan_to_num(b)
    rows = []
    for sign in [1, -1]:
        z = sign * scores
        for l, y, x in np.argwhere((z >= 5) & (maximum_filter(z, size=(5, 5, 5)) == z)):
            rows.append(
                dict(
                    band=k,
                    sign=sign,
                    air=round(v[l], 4),
                    x=x,
                    y=y,
                    selection=round(float(z[l, y, x]), 3),
                )
            )
    print(f, k, len(rows), sum(r["sign"] < 0 for r in rows), int(ok.sum()), flush=True)
    return rows, dict(band=k, usable=int(ok.sum()), tested=ok.size, total=len(rows))


def ready(f, k, js):
    return all((cache / f"{f}-{j}-{k}.csv").exists() for j in js)


def run(f):
    seen = set()
    rows = []
    record = []
    for it in range(200):
        for k in bands:
            if k in seen or not ready(f, k, parts(f, 0)):
                continue
            a, b = scan(f, k)
            rows += a
            record.append(b)
            seen.add(k)
            save(f + "-coverage.csv", record)
            if len(seen) == 6:
                rows.sort(
                    key=lambda t: (t["band"], -t["sign"], t["air"], t["x"], t["y"])
                )
                sky = mer(f)
                mx, my = np.array([(float(t["ra"]), float(t["dec"])) for t in sky]).T
                for num, t in enumerate(rows):
                    ra, dec = position(f, float(t["x"]), float(t["y"]))
                    ds = np.hypot((mx - ra) * np.cos(np.radians(dec)), my - dec) * 3600
                    t.update(
                        id=num,
                        ra=round(float(ra), 8),
                        dec=round(float(dec), 8),
                        distance=round(ds.min(), 3),
                        euclid=sky[ds.argmin()]["object_id"],
                    )
                save(f + "-trials.csv", rows)
                return
        time.sleep(5)
    raise RuntimeError("Check incomplete bands")


if __name__ == "__main__":
    run(sys.argv[1])
