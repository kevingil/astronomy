"""Post-selection check, comparing real and shifted secondary-line templates on both signs."""

import sys

from survey import load, clean, maximum_filter
from measure import np, save, plt

a, w, world = load()
_, s, *_ = clean(a)
rng = np.random.default_rng(19454)
deltas = np.zeros((2001, 2))
deltas[1:] = rng.uniform(1500, 7000, (2000, 2)) * rng.choice([-1.0, 1.0], (2000, 2))
rows = []
ranks = []
for sign in [1, -1]:
    g = s * sign
    k, j, i = np.where((g > 4) & (g == maximum_filter(g, (7, 5, 5))))
    one = w[k] / 5008.24
    # Require both secondary wavelengths to remain on the array at the largest shift.
    take = (
        (one > 6)
        & (one < 10.5)
        & (one * 4960.295 * 0.976 > w.min() + 20)
        & (one * 6564.61 * 1.024 < w.max() - 20)
    )
    k, j, i, one = [a[take] for a in [k, j, i, one]]
    strong = g[k, j, i]

    def support(l, d):
        pred = one[None, :] * l * (1 + d[:, None] / 299792.458)
        idx = np.rint((pred - w[0]) / (w[1] - w[0])).astype(int)
        assert np.all((idx > 2) & (idx < len(w) - 3))
        return np.maximum.reduce(
            [
                np.where(abs(w[idx + h] - pred) < 19, g[idx + h, j, i], -np.inf)
                for h in range(-2, 3)
            ]
        )

    weak = support(4960.295, deltas[:, 0])
    ha = support(6564.61, deltas[:, 1])
    score = np.minimum(np.minimum(weak, ha), strong[None, :] / 3.0)
    for n, k0 in enumerate(np.argmax(score, axis=1)):
        rows.append(
            dict(
                sign=sign,
                trial=n,
                weak_kms=deltas[n, 0],
                ha_kms=deltas[n, 1],
                x=i[k0],
                y=j[k0],
                z=one[k0] - 1,
                n=len(one),
                primary=strong[k0],
                weak=weak[n, k0],
                ha=ha[n, k0],
                minimum=score[n, k0],
            )
        )
    for h in np.argsort(-score[0])[:12]:
        ranks.append(
            dict(
                sign=sign,
                x=i[h],
                y=j[h],
                z=one[h] - 1,
                primary=strong[h],
                weak=weak[0, h],
                ha=ha[0, h],
                score=score[0, h],
            )
        )
    print(
        sign,
        len(one),
        score[0].max(),
        np.quantile(score.max(axis=1), [0.1, 0.5, 0.9, 0.99, 1]),
        sum(score[1:].max(axis=1) >= score[0].max()),
    )
save("shifted", rows)
save("leaders", ranks)
