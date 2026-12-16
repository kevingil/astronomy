"""Independent line fits in the coadd and constituent detector placements."""

from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad

from dither import trial
from survey import base, load, np, save

lines = {"Hb": 4862.68, "O3w": 4960.295, "O3": 5008.24, "Ha": 6564.61}
seed = float(trial["z"])


def spectrum(a, x, y, r=1.6):
    j, i = np.indices(a.shape[1:])
    dist = np.hypot(i - x, j - y)
    m = dist < r
    c = np.nanmedian(a[:, (dist > 3.5) & (dist < 5.5)], axis=1)
    valid = np.isfinite(a[:, m]).sum(axis=1)
    return np.nanmean(a[:, m], axis=1) - c, valid / m.sum()


def fit(v, p, rest):
    center = rest * (1 + seed)
    use = (abs(v - center) < 139) & np.isfinite(p)
    x = v[use] - center
    y = p[use]
    if len(x) < 15:
        return None
    sig = mad(y[abs(x) > 45], scale="normal")

    def residual(t):
        b, s, h, u, w = t
        return (y - b - s * x - h * np.exp(-0.5 * ((x - u) / w) ** 2)) / sig

    res = least_squares(
        residual,
        [0, 0, max(y[abs(x) < 20].max(), 0), 3, 9],
        bounds=([-np.inf, -np.inf, 0, -18, 4], [np.inf, np.inf, 100, 18, 24]),
        loss="soft_l1",
    )
    _b, _s, h, u, w = res.x
    return {
        "wavelength": center + u,
        "z": (center + u) / rest - 1,
        "peak": h,
        "scatter": sig,
        "contrast": h / sig,
        "width": w,
        "flux_proxy": h * w / (center + u) ** 2,
    }


def extract(j, det, a, v, x, y, r=1.6):
    p, weight = spectrum(a, x, y, r)
    rows = []
    for name, l in lines.items():
        if det == 1 and name == "Ha" or det == 2 and name != "Ha":
            continue
        out = fit(v, p, l)
        if out:
            rows.append(
                dict(
                    exposure=j,
                    det=det,
                    radius=r,
                    line=name,
                    coverage=weight[np.argmin(abs(v - l * (1 + seed)))],
                    **out,
                )
            )
    return rows


def main():
    a, v, _ = load()
    out = []
    for r in (1.6, 1.1, 2.1, 2.6):
        out.extend(extract(0, 0, a, v, int(trial["x"]), int(trial["y"]), r))
    for j in range(1, 5):
        for det in [1, 2]:
            d = np.load(base / f"d{j}-{det}.npz")
            out.extend(extract(j, det, d["a"].astype(float), d["v"], d["x"], d["y"]))
    for r in out:
        print(
            r["exposure"],
            r["radius"],
            r["line"],
            round(r["coverage"], 2),
            round(r["z"], 5),
            round(r["contrast"], 2),
            round(r["width"], 1),
        )
    save("fits", out)


if __name__ == "__main__":
    main()
