"""Use survey-17 IFU signed doublets, with an additional H-alpha diagnostic."""

from archive import WCS, base, fits, np, save, sys

from scipy.ndimage import gaussian_filter as gf, maximum_filter
from scipy.stats import median_abs_deviation as mad
import warnings

warnings.filterwarnings("ignore", message="All-NaN slice encountered")


def clean(a):
    m = np.isfinite(a)
    image = np.nanmedian(a[::3], axis=0)
    oy, ox = np.unravel_index(np.nanargmax(image), image.shape)
    y, x = np.indices(image.shape)
    r = np.hypot(x - ox, y - oy)
    mask = (r >= 4) & (r < 19) & (m.mean(0) > 0.73)
    ref = np.nanmedian(a[:, mask], axis=1)
    a = np.where(m, a - np.nan_to_num(ref[:, None, None]), 0.0)

    def smooth(s, w=0.92):
        den = gf(m.astype("f"), (s, w, w))
        return gf(a, (s, w, w)) / np.maximum(den, 0.1), den

    b, ok = smooth(1.65)
    cont, cok = smooth(16.0)
    # Track and subtract the point-like quasar using the local continuum ratio.
    core = r <= 1.6
    g = np.median(b[:, core], axis=1)
    u = np.median(cont[:, core], axis=1)
    ratio = np.clip((g - u) / np.maximum(u, np.median(u) * 0.08), -1, 3)
    resid = b - cont - ratio[:, None, None] * cont
    good = (ok > 0.92) & (cok > 0.80) & mask[None]
    c = np.nanmedian(np.where(good, resid, np.nan), axis=(1, 2))
    resid -= np.nan_to_num(c)[:, None, None]
    samp = np.where(good, resid, np.nan)
    across = 1.4826 * np.nanmedian(abs(samp), axis=(1, 2))
    local = np.zeros_like(resid)
    for i in range(0, len(a), 100):
        local[i : i + 100] = 1.4826 * np.nanmedian(
            abs(samp[max(i - 80, 0) : i + 180]), axis=0
        )
    z = resid / np.maximum(np.maximum(across[:, None, None], local), 0.000001)
    z[~good | ~np.isfinite(z)] = 0
    return (ox, oy), z, resid, image, g


def load():
    d = np.load(base / "J0454.npz")
    a = d["a"].astype("f")
    v = d["v"] * 1e4
    w = WCS(fits.Header.fromstring(d["h"].item()))
    return a, v, w


def search():
    a, v, w = load()
    (x0, y0), s, _diff, image, g = clean(a)
    print(x0, y0, w.pixel_to_world_values(x0, y0))
    rows = []
    summary = []
    for sign in [1, -1]:
        z = s * sign
        k, j, i = np.where((z > 4) & (z == maximum_filter(z, (7, 5, 5))))
        red = v[k] / 5008.24 - 1
        m = (red > 5) & (red < 9.5)
        k, j, i, red = k[m], j[m], i[m], red[m]

        def support(rest, red=red, z=z, i=i, j=j):
            idx = np.rint(((1 + red) * rest - v[0]) / (v[1] - v[0])).astype(int)
            candidates = np.clip(idx[:, None] + np.arange(-2, 3), 0, len(v) - 1)
            valid = np.abs(v[candidates] - (1 + red[:, None]) * rest) < 19
            return np.max(
                np.where(valid, z[candidates, j[:, None], i[:, None]], -99), axis=1
            )

        weak, hb, ha = [support(rest) for rest in [4960.295, 4862.68, 6564.61]]
        strong = z[k, j, i]
        summary.append(
            {
                "sign": sign,
                "peaks": len(strong),
                "pairs": sum(weak >= 2.5),
                "triples": sum((weak >= 2.5) & (hb > 2)),
                "quad": sum((weak >= 2.5) & (hb > 2) & (ha > 2)),
            }
        )
        for n in range(len(strong)):
            if weak[n] < 2.5:
                continue
            ra, dec = w.pixel_to_world_values(i[n], j[n])
            rows.append(
                {
                    "sign": sign,
                    "x": i[n],
                    "y": j[n],
                    "x0": x0,
                    "y0": y0,
                    "east": (x0 - i[n]) * 0.1,
                    "north": (j[n] - y0) * 0.1,
                    "ra": float(ra),
                    "dec": float(dec),
                    "z": red[n],
                    "strong": strong[n],
                    "weak": weak[n],
                    "hb": hb[n],
                    "ha": ha[n],
                }
            )
    save("counts", summary)
    print(summary)
    if rows:
        save("pairs", sorted(rows, key=lambda r: -(r["strong"] + r["weak"] + r["hb"])))
    np.savez_compressed(base / "core.npz", g=g, v=v, x=x0, y=y0, img=image)


if __name__ == "__main__":
    search()
