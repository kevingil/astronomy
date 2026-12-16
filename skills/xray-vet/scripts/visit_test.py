"""Low-count constant-flux diagnostic. Requires NumPy and SciPy, no network."""

import argparse
import csv
import json

import numpy as np
from scipy.optimize import brentq
from scipy.special import xlogy
from scipy.stats import binom


def test_visits(on, response, background, draws=100000, seed=42):
    """Condition on total counts. Background and response shape are plug-in estimates."""
    y, w, b = (np.asarray(x, dtype=float) for x in (on, response, background))
    if y.ndim != 1 or y.size < 2 or w.shape != y.shape or b.shape != y.shape:
        raise ValueError("Supply at least two visits of matching length")
    if not np.isfinite([y, w, b]).all() or (w <= 0).any() or (b < 0).any():
        raise ValueError("Require finite positive response and nonnegative background")
    if (y < 0).any() or (y != np.floor(y)).any() or y.sum() == 0 or draws < 1:
        raise ValueError("Require integer counts, a nonzero total and positive draws")
    n = int(y.sum())
    w = w / w.sum()

    # Maximize the joint Poisson likelihood over nonnegative total source counts.
    def score(s):
        return np.sum(y * w / np.maximum(w * s + b, np.finfo(float).tiny)) - 1

    scale = n if not b.any() else (0 if score(0) <= 0 else brentq(score, 0, n + 1))
    if scale == 0:
        raise ValueError("No positive fitted source flux")
    mu = w * scale + b
    p = mu / mu.sum()
    expected = n * p

    def dev(a):
        return 2 * np.sum(xlogy(a, a / expected), axis=-1)

    d = dev(y)
    tails = binom.cdf(y, n, p)
    # Lookup table retains the discreteness of each visit's lower tail.
    table = binom.cdf(np.arange(n + 1)[:, None], n, p)
    rng = np.random.default_rng(seed)
    lo = any_change = 0
    for start in range(0, draws, 10000):
        a = rng.multinomial(n, p, size=min(draws - start, 10000))
        any_change += np.count_nonzero(dev(a) >= d - 1e-10)
        lo += np.count_nonzero(table[a, np.arange(y.size)].min(axis=1) <= tails.min())
    return dict(
        total=n,
        expected=expected.tolist(),
        single_lower_tail=tails.tolist(),
        min_tail_visit_index=int(tails.argmin()),
        p_any_dip=(lo + 1) / (draws + 1),
        deviance=float(d),
        p_any_change=(any_change + 1) / (draws + 1),
        draws=draws,
        seed=seed,
        background_plugin=bool(b.any()),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("csv", help="CSV columns visit,on,response,background")
    ap.add_argument("--draws", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    with open(a.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    ids = [r["visit"] for r in rows]
    if len(set(ids)) != len(ids) or not all(ids):
        ap.error("Provide one unique ID per exposure")
    stats = test_visits(
        *[[r[k] for r in rows] for k in ("on", "response", "background")],
        a.draws,
        a.seed,
    )
    print(json.dumps(dict(visits=ids, **stats), indent=2))


if __name__ == "__main__":
    main()
