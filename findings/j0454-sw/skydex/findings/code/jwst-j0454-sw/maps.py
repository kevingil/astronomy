"""Local Gaussian morphology and control tests on continuum-subtracted IFU line maps."""

import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad

from confirm import base, lines, load, np, save, spectrum

z = 6.33305


def line_map(a, v, rest):
    dw = v - (1 + z) * rest
    skin = (abs(dw) > 50) & (abs(dw) < 135)
    ok = abs(dw) < 18
    broad = np.nanmedian(a[skin], axis=0)
    w = np.exp(-0.5 * (dw[ok] / 9) ** 2)
    val = np.average(a[ok], weights=w, axis=0) - broad
    return val


def locate(im, x, y):
    r, c = np.indices(im.shape)
    t = (np.hypot(r - y, c - x) < 4.2) & np.isfinite(im)

    def func(p):
        b, h, u, v, s = p
        return (
            im - b - h * np.exp(-0.5 * ((c - x - u) ** 2 + (r - y - v) ** 2) / s**2)
        )[t]

    sc = mad(im[t], scale="normal")
    res = least_squares(
        func,
        [0, max(im[t].max(), 0.1), 0, 0, 1],
        bounds=([-30, 0, -1.8, -1.8, 0.45], [30, 100, 1.8, 1.8, 2.5]),
        loss="soft_l1",
        f_scale=max(0.1, sc),
    )
    _b, h, u, v, s = res.x
    return {"east": -u * 0.1, "north": v * 0.1, "fwhm": s * 0.23548, "peak": h}


def test(im, x, y):
    j, i = np.indices(im.shape)
    r = np.hypot(i - 22, j - 25)

    def aperture(dx, dy):
        k = np.hypot(i - dx, j - dy)
        if np.isfinite(im[k < 1.6]).sum() < 8:
            return np.nan
        return np.nanmean(im[k < 1.6]) - np.nanmedian(im[(k > 3.5) & (k < 5.5)])

    pts = (r > 5) & (r < 19) & (np.hypot(i - x, j - y) > 4)
    sample = np.array([aperture(c, t) for c, t in zip(i[pts], j[pts])])
    sample = sample[np.isfinite(sample)]
    v = aperture(x, y)
    return {
        "signal": v,
        "control_median": np.median(sample),
        "control_mad": mad(sample, scale="normal"),
        "n": len(sample),
        "higher": int(sum(sample >= v)),
        "reflected": aperture(44 - x, 50 - y),
        "qso": aperture(22, 25),
    }


def run():
    a, v, _ = load()
    rows = []
    controls = []
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5))
    x = 28
    y = 9
    w, ax = plt.subplots(2, 4, figsize=(11, 6))
    for l, (name, rest) in enumerate(lines.items()):
        m = line_map(a, v, rest)
        c = test(m, x, y)
        controls.append(dict(line=name, **c))
        rows.append(dict(line=name, j=0, **locate(m, x, y)))
        q = axes[0, l]
        q.imshow(
            m,
            origin="lower",
            cmap="magma",
            vmin=-c["control_mad"],
            vmax=max(0.35, c["signal"] * 2),
        )
        q.set(
            xlim=(18, 38),
            ylim=(0, 19),
            xticks=[],
            yticks=[],
            title=["Hβ", "[O III] 4960", "[O III] 5008", "Hα"][l],
        )
        q.add_patch(plt.Circle((x, y), 2.2, ec="cyan", fc="none", lw=1))
        p = spectrum(a, x, y)[0]
        sub = abs(v - rest * (1 + z)) < 100
        q = axes[1, l]
        q.plot(v[sub] - rest * (1 + z), p[sub], color="#175798")
        q.axvline(0, c="orange", ls=":")
        q.set_xlabel("Offset (Å)")
        if l == 0:
            q.set_ylabel("MJy / sr")
        for j in range(1, 5):
            det = 2 if name == "Ha" else 1
            d = np.load(base / f"d{j}-{det}.npz")
            m = line_map(d["a"].astype(float), d["v"], rest)
            rows.append(dict(line=name, j=j, **locate(m, d["x"], d["y"])))
            if name in ("O3", "Ha"):
                s = ax[0 if name == "O3" else 1, j - 1]
                s.imshow(m, cmap="magma", origin="lower", vmin=-0.4, vmax=4)
                s.add_patch(plt.Circle((d["x"], d["y"]), 2.1, ec="cyan", fc="none"))
                s.set(xticks=[], yticks=[], title=f"Dither {j}" if name == "O3" else "")
                if j == 1:
                    s.set_ylabel("[O III] 5008" if name == "O3" else "Hα")
    fig.suptitle("G395H    /    Fixed sky aperture at z = 6.33305")
    fig.tight_layout()
    fig.savefig(base / "lines.png", dpi=125)
    w.suptitle("Detector placements   ·   White areas lack coverage")
    w.tight_layout()
    w.savefig(base / "dithers.png", dpi=110)
    save("centroids", rows)
    save("controls", controls)


if __name__ == "__main__":
    run()
