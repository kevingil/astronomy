"""Supplemental ASPIRE controls. Run in a scratch repeat-ifu/slitless directory."""

import os
import sys
from itertools import combinations

from fetch import here, save

sys.path.insert(0, os.getcwd())
import measure as m
import numpy as np

data = np.array([m.strip(t)[1] for t in m.read("frames.csv")])
rows = []
for n in (3, 5):
    for idx in combinations(range(6), n):
        result, _ = m.test(data[list(idx)], "split")
        rows.append(
            dict(
                exposures="".join(str(i + 1) for i in idx),
                **{r["name"]: r["score"] for r in result},
            )
        )
save(here / "subsets.csv", rows)
# Inject a 5008 line at the combined apparent strength after registration.
# These trials evaluate loss from stacking and local noise only.
out = []
for label, stack in [("first", data[:3]), ("last", data[3:]), ("all", data)]:
    y = m.dy[:, None]
    base = m.test(stack, "base")[0][0]
    for level in [0, 1]:
        scores = []
        for lag in np.arange(-0.085, 0.082, 0.006):
            if abs(lag) < 0.009 or abs(lag + 0.036) < 0.009 or abs(lag - 0.036) < 0.009:
                continue
            w = 0.500824 * (1 + m.z) + lag
            shifted = stack + level * 2 * 0.0021189223 * 5.347 * np.exp(
                -0.5 * ((m.v - w) / 0.0015) ** 2 - 0.5 * (y / 1.25) ** 2
            )
            g = m.gaussian_filter(
                np.nan_to_num(np.nanmedian(shifted, axis=0)), (1.25, 1.5)
            )
            mask = (abs(y) <= 17) & (abs(m.v - w) < 0.045) & (abs(m.v - w) > 0.006)
            sc = m.mad(g[mask], scale="normal")
            scores.append((g[36, np.argmin(abs(m.v - w))] - np.median(g[mask])) / sc)
        out.append(
            dict(
                split=label,
                injected=level,
                actual=base["score"],
                n=len(scores),
                median=np.median(scores),
                above2=sum(t >= 2 for t in scores),
                above4=sum(t >= 4 for t in scores),
            )
        )
save(here / "sensitivity.csv", out)
