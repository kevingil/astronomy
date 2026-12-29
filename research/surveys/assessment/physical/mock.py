"""Forward controls with spatially correlated noise from line-free neighboring wavelengths."""

from mapping import *
from scipy.stats import rankdata

rng = np.random.default_rng(4819)


# Construct independent early and late residuals for every draw using resampled channels.
# Draw whole maps to keep spatial correlations. Approximate spectral covariance separately.
def noises(start):
    blank = (abs(w - 7163.6) > 13) & (abs(w - 7163.6) < 36)
    pool = np.nan_to_num(raw[start : start + 2, blank].mean(0))
    pool -= pool.mean(0)
    n = sum(abs(w - 7163.6) < 7.8)
    # 100 realizations, normalization against real scatter in the outer field
    samples = pool[rng.integers(len(pool), size=(100, n))].sum(1)
    ok = (np.hypot(X, Y) > 8) & (np.hypot(X, Y) < 12)
    from scipy.stats import median_abs_deviation

    samples *= median_abs_deviation(oxygen(start)[ok]) / median_abs_deviation(
        samples[:, ok].ravel()
    )
    return samples


def npix(arr, p):
    return np.stack([sample(img, p, cen, 0.2) for img in arr])


def forward(row, start):
    sigma = np.sqrt(np.mean(seeing[start : start + 2] ** 2)) / 0.2 / 2.35482
    return lc.predict(row, X, Y, w[abs(w - 7163.6) < 10], sigma).sum(0)


def rho(x, y):
    def norm(q):
        z = rankdata(q, axis=1)
        z -= z.mean(1, keepdims=True)
        return z / np.linalg.norm(z, axis=1, keepdims=True)

    return (norm(x) * norm(y)).sum(1)


noise0 = npix(noises(0), b)
noise1 = npix(noises(2), a)
tests = []
for row in read(cat.parent / "decision/mg.csv"):
    p = np.fromstring(row["params"], sep=" ")[:11]
    d, near = cKDTree(m.coords(p, b)).query(m.coords(p, a), k=16)
    ok = allowed & (d[:, 0] < 0.04)
    ww = np.exp(-0.5 * (d[ok] / 0.025) ** 2)
    ww /= ww.sum(1)[:, None]
    baseline = next(
        t["rho"] for t in out if t["band"] == "oxygen" and t["bcg"] == row["bcg"]
    )
    lens = next(
        r
        for r in lc.read("lens_cases.csv")
        if r["model"] == "magnesium" and r["bcg"] == row["bcg"]
    )
    for model in (case, lens):
        vals = sample(forward(model, 0), b, cen, 0.2) + noise0
        pred = np.stack([(v[near[ok]] * ww).sum(1) for v in vals])
        later = sample(forward(model, 2), a, cen, 0.2) + noise1
        cor = rho(pred, later[:, ok])
        tests.append(
            dict(
                bcg=row["bcg"],
                model=model["model"],
                observed=baseline,
                median=round(np.median(cor), 5),
                low=round(np.percentile(cor, 5), 5),
                high=round(np.percentile(cor, 95), 5),
                at_least_observed=sum(cor >= baseline),
                draws=len(cor),
            )
        )
save("mock.csv", tests)
