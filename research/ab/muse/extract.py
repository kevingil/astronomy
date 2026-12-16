"""Freeze local spectra and continuum-subtracted channel maps for sign controls too."""

from search import *
from scipy.sparse import csr_matrix


def extract(f):
    t = read(f + "-trials.csv")
    xx, yy, centers = np.array([[float(a[k]) for a in t] for k in ["x", "y", "air"]])
    spectra = []
    waves = []
    images = np.full((len(offsets(f)), len(t), 25, 25), np.nan, "f")
    Y, X = np.mgrid[-12:13, -12:13]
    for j, (dx, dy) in enumerate(offsets(f)):
        x = xx + dx
        y = yy + dy
        px = x.round().astype(int)[:, None, None] + X
        py = y.round().astype(int)[:, None, None] + Y
        r = np.hypot(px - x[:, None, None], py - y[:, None, None])

        def norm(a):
            return a / a.sum(axis=(1, 2), keepdims=True)

        weights = norm(np.exp(-0.5 * (r / 1.6) ** 2) * (r <= 3.5)) - norm(
            (r >= 5) & (r <= 8)
        )
        m, n, o = np.nonzero(weights)
        spec = []
        wv = []
        for k in bands:
            v, a, w = openblock(f, j, k)
            _, h, l = a.shape
            inside = (px >= 0) & (py >= 0) & (px < l) & (py < h)
            safe = np.all(inside | (r > 8), axis=(1, 2))
            psf = csr_matrix(
                (
                    weights[m, n, o].astype("f"),
                    (m, np.clip((py * l + px)[m, n, o], 0, h * l - 1)),
                ),
                shape=(len(x), h * l),
            )
            sl = (v >= k - 0.625) & (v < k + 749.375)
            spec.append(psf @ a[sl].reshape(-1, h * l).T.copy())
            spec[-1][~safe] = np.nan
            wv.append(v[sl])
            for i in np.where([int(b["band"]) == k for b in t])[0]:
                if not inside[i].all():
                    continue
                c = np.abs(v - centers[i])
                sig = c <= 4
                side = (c >= 10) & (c <= 23)
                im = a[:, py[i], px[i]]
                images[j, i] = np.average(
                    im[sig], axis=0, weights=np.exp(-0.5 * (c[sig] / 1.25) ** 2)
                ) - np.nanmedian(im[side], axis=0)
        spectra.append(np.hstack(spec))
        waves.append(np.concatenate(wv))
        print("extracted", f, j, spectra[-1].shape, flush=True)
    np.savez_compressed(f + "-spectra.npz", spec=spectra, wave=waves, images=images)


if __name__ == "__main__":
    extract(sys.argv[1])
