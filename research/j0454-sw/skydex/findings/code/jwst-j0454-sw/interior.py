"""Test evidence using only the best covered constituent detector placements."""

import matplotlib.pyplot as plt

from confirm import base, fit, lines, np, save, spectrum


def run():
    rows = []
    tests = []
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.3))
    for k, (name, rest) in enumerate(lines.items()):
        det = 2 if name == "Ha" else 1
        keep = []
        for j in range(1, 5):
            d = np.load(base / f"d{j}-{det}.npz")
            a = d["a"].astype(float)
            v = d["v"]
            x, y = d["x"], d["y"]
            core = np.abs(v - rest * 7.33305) < 18
            mask = np.isfinite(a[core]).all(axis=0)
            rr, cc = np.indices(mask.shape)
            distance = np.hypot(rr - y, cc - x)
            min_dist = distance[~mask].min() if (~mask).any() else np.inf
            p, _ = spectrum(a, x, y)
            use = min_dist >= 3.0
            rows.append(
                {
                    "line": name,
                    "j": j,
                    "nearest_invalid_arcsec": min_dist * 0.1,
                    "keep": use,
                }
            )
            if use:
                keep.append(p)
                axes[k].plot(
                    v - rest * 7.33305, p, lw=1, alpha=0.6, label=f"Dither {j}"
                )
        if not keep:
            continue
        s = np.mean(keep, axis=0)
        out = fit(v, s, rest)
        tests.append(dict(line=name, n=len(keep), **out))
        axes[k].plot(v - rest * 7.33305, s, color="#18334d", label="Mean")
        axes[k].axvline(0, ls=":", c="#c87f32")
        axes[k].set(
            title=["Hβ", "[O III] 4960", "[O III] 5008", "Hα"][k],
            xlabel="Offset (Å)",
            xlim=(-95, 95),
        )
        if k == 0:
            axes[k].legend(fontsize=7)
            axes[k].set_ylabel("MJy / sr")
    fig.tight_layout()
    fig.savefig(base / "interior.png", dpi=120)
    save("mask", rows)
    save("interior", tests)


if __name__ == "__main__":
    run()
