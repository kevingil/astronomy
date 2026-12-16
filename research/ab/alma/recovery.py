"""Deterministic diagnostic injections. Results never enter detection tables."""

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from discover import read, save
from lines import score, setup, widths


def inject(name):
    h, b, f, mask, dist, _, good = setup(name)
    step = h["CDELT2"] * 3600
    yy, xx = np.indices(dist.shape)
    rng = np.random.default_rng(sum(map(ord, name)))
    phi = rng.uniform(0, 2 * np.pi)
    rows = []
    for idx, w in enumerate(widths):
        # Rotate width-to-radius pairing between cubes.
        r = [0.2, 0.65, 1.1][(idx + int(name[-2:])) % 3]
        y0, x0 = np.unravel_index(dist.argmin(), dist.shape)
        y = int(round(y0 + r * np.sin(phi + 2 * idx) / (2 * step)))
        x = int(round(x0 + r * np.cos(phi + 2 * idx) / (2 * step)))
        i = round((0.22 + 0.28 * idx) * len(f))
        q, valid, std = score(b, good, mask, w)
        assert valid[i]
        # Circular Gaussian approximates the geometric mean restoring beam.
        sigma = np.sqrt(h["BMAJ"] * h["BMIN"]) / (2.355 * h["CDELT2"] * 2)
        spatial = gaussian_filter(
            np.exp(-0.5 * ((xx - x) ** 2 + (yy - y) ** 2) / sigma**2), 0.9
        )
        temporal = np.exp(-0.5 * ((np.arange(len(f)) - i) / w) ** 2)
        gain = gaussian_filter1d(temporal, w)[i] * spatial[y, x]
        for level in [4, 8]:
            amp = level * std[i] / gain
            trial = b + (amp * temporal[:, None, None] * spatial[None, :, :]).astype(
                "f"
            )
            z, _, _ = score(trial, good, mask, w)
            window = np.hypot(xx - x, yy - y) * 2 * step <= 3600 * h["BMAJ"]
            peak = z[abs(np.arange(len(f)) - i) <= w][:, window].max()
            rows.append(
                dict(
                    name=name,
                    sigma=w,
                    radius=dist[y, x],
                    chan=i,
                    x=x,
                    y=y,
                    nominal=level,
                    amplitude_mJy=amp * 1000,
                    noise_before=q[i, y, x],
                    score_at_source=z[i, y, x],
                    local_peak=peak,
                    recovered=int(peak >= 6),
                )
            )
    return rows


if __name__ == "__main__":
    rows = []
    for t in read("cubes"):
        rows.extend(inject(t["name"]))
        save("injections", rows)
