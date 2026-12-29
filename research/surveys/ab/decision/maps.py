from arc import *
from scipy.ndimage import gaussian_filter


def features():
    maps = []
    grid = np.arange(-10, 10.01, 0.1)
    X, Y = np.meshgrid(grid, grid)
    for j in range(4):
        w, a, x, y = product(j, 7050)
        m = np.array(
            [
                map_coordinates(t, [(Y - y[0, 0]) / 0.2, (X - x[0, 0]) / 0.2], order=1)
                for t in [np.median(a[(w > 7220) & (w < 7540)], axis=0)]
            ]
        )
        em = []
        for rest, z in [([2586.65, 2600.17], 1.772), ([2796.35, 2803.53], 1.7702)]:
            h = line_template(w, rest, z, 2.6)
            ct = np.mean(rest) * (1 + z) / 1.000277
            sel = (abs(w - ct) < 62) & (h < 0.01) & (abs(w - 7164) > 10)
            cont = np.median(a[sel], axis=0)
            v = cont - np.einsum("i,ijk->jk", h, a) / h.sum()
            em.append(
                map_coordinates(v, [(Y - y[0, 0]) / 0.2, (X - x[0, 0]) / 0.2], order=1)
            )
        maps.append(np.concatenate([m, em]))
    return X, Y, np.array(maps)


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    x, y, d = features()
    np.savez(out / "map.npz", x=x, y=y, d=d)
    from fit import F, x as ix, y as iy

    from matplotlib.colors import LinearSegmentedColormap

    dark = "#08131f"
    ink = "#f5f2e9"
    blue = "#62e5dc"
    gold = "#ffd286"
    muted = "#afc3d4"
    plt.rcParams.update(
        {
            "figure.facecolor": dark,
            "axes.facecolor": dark,
            "text.color": ink,
            "axes.edgecolor": "#304254",
            "font.family": "DejaVu Sans",
        }
    )
    f = plt.figure(figsize=(14, 7.3))
    f.text(
        0.04,
        0.934,
        "SPT–CL J0411−4819     /     ESO VLT · MUSE      /      21–25 OCT 2025",
        size=13,
        color=blue,
        family="monospace",
    )
    f.text(
        0.038, 0.839, "Two redshifts behind the same cluster", size=30, weight="bold"
    )
    f.text(
        0.04,
        0.776,
        "The outer arc constrains the lens. Whether the two inner gas peaks repeat remains unresolved.",
        size=15,
        color=muted,
    )
    oxygen = map_coordinates(
        F[2], [(y - iy.min()) / 0.2, (x - ix.min()) / 0.2], order=1
    )
    mag = gaussian_filter(d[:, 2].mean(0), 1.8)
    cont = d[:, 0].mean(0)
    for j, (name, sub, t, tone) in enumerate(
        [
            (
                "Foreground light",
                "Continuum  ·  7220–7540 Å",
                np.arcsinh(cont / 1.6) / 4.35,
                ink,
            ),
            ("Outer arc", "Mg II absorption  ·  z ≈ 1.77", mag / 2.6, gold),
            (
                "Inner gas",
                "[O II] emission  ·  z ≈ 0.922",
                np.arcsinh(oxygen / 22) / 3,
                blue,
            ),
        ]
    ):
        left = 0.04 + 0.315 * j
        ax = f.add_axes([left, 0.121, 0.289, 0.5542])
        cmap = LinearSegmentedColormap.from_list(
            "map", ["#050c14", "#1a3443", tone, "#fffbed"]
        )
        ax.imshow(
            t,
            origin="lower",
            extent=(-10.05, 10.05, -10.05, 10.05),
            vmin=0.05,
            vmax=1.08,
            cmap=cmap,
        )
        ax.set(xticks=[], yticks=[])
        ax.plot(0, 0, "+", ms=7, color="white")
        ax.plot([-8.5, -5.5], [-8.55, -8.55], lw=2, color=ink)
        ax.text(-7, -8, "3″", size=10, ha="center")
        ax.text(8.9, -8.6, "N ↑   E ←", size=10, ha="right")
        f.text(left, 0.718, name, color=tone, size=17, weight="bold")
        f.text(left, 0.685, sub, color=muted, size=11)
        if j == 2:
            for p, k in [(A, "A"), (B, "B")]:
                ax.add_patch(plt.Circle(p, 0.85, edgecolor=ink, fill=False))
                ax.text(p[0] - 1.95, p[1] + 0.2, k, fontsize=13, weight="bold")
    f.text(
        0.04,
        0.054,
        "Same sky area in each panel. The cross marks the central galaxy. Each wavelength map uses its own brightness scale.",
        size=12,
        color=muted,
    )
    target = ROOT / "research/spt0411-inner/images/two-redshifts.png"
    target.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(target, dpi=130)
