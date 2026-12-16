"""Offline checks. Synthetic sky with a known source and an invalid pixel."""

import numpy as np
from forced import measure, template

rng = np.random.default_rng(1234)
sky = rng.normal(100, 1, (200, 200))
j, i = np.mgrid[-6:7, -6:7]
p = np.exp(-(i * i + j * j) / (2 * 1.3**2))
p /= p.sum()
ref = np.array([[20 * k, 12] for k in range(1, 10)])
for x, y in ref:
    sky[y - 6 : y + 7, x - 6 : x + 7] += 500 * p
psf, stars, info = template(sky, ref, np.full(len(ref), 500))
assert abs(info[-1] - 1.3 * 2.355) < 0.1
controls = np.array([[x, y] for x in range(10, 191, 16) for y in range(35, 160, 16)])
target = np.array([[100, 180]])
blank = measure(sky, target, controls, psf, stars)
sky[174:187, 94:107] += 25 * p
result = measure(sky, target, controls, psf, stars)
assert abs((result["flux"] - blank["flux"])[0] - 25) < 1
assert result["recovery"] > 0.8
sky[180, 100] = np.nan
try:
    measure(sky, target, controls, psf, stars)
except ValueError:
    pass
else:
    raise AssertionError("Accepted invalid target")
print("Synthetic stellar profile, known flux increment and mask checks passed.")
