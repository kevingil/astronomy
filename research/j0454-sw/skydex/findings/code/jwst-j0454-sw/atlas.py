"""A sky comparison anchored on the quasar. No synthetic stars or deconvolution."""

from measure import *
import matplotlib as mpl
from scipy.ndimage import gaussian_filter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.patches import Circle

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": "#183049",
        "axes.labelcolor": "#25425e",
        "xtick.color": "#395770",
        "ytick.color": "#395770",
        "axes.edgecolor": "#89a0b3",
    }
)


def main():
    fig = plt.figure(figsize=(11, 8.3), facecolor="#f9fbfc")
    fig.text(
        0.048,
        0.947,
        "A candidate emitter behind J0454−4448",
        fontsize=23,
        fontweight="bold",
    )
    fig.text(
        0.05,
        0.905,
        "JWST   /   NIRSpec G395H      •      28 Dec 2024      •      North up, east left",
        color="#597188",
    )
    top = fig.add_gridspec(
        1, 2, top=0.845, bottom=0.39, left=0.045, right=0.955, wspace=0.035
    )
    c = LinearSegmentedColormap.from_list(
        "field", ["#060e1b", "#132239", "#365a75", "#8ed4df", "#fff5c5", "#fffffc"]
    )
    c.set_bad("#d5dfe6")
    xc, yc = 22, 25
    cont = np.nanmedian(im[(lam > 35800) & (lam < 37200)], axis=0)
    line = band(f0)[0]
    # Native 17 by 17 pixels around the discovery aperture, shown without smoothing.
    stamp = np.arcsinh(line[1:18, 20:37] / 0.22)
    plt.imsave(
        "oxygen.png",
        np.repeat(np.repeat(stamp, 30, axis=0), 30, axis=1),
        origin="lower",
        cmap=c,
        vmin=-1.55,
        vmax=3.6,
    )
    for k, (title, arr, b, lo, hi) in enumerate(
        [
            ("Continuum   /   foreground quasar", cont, 0.032, -1.4, 7),
            ("Ionized oxygen   /   background emitter", line, 0.22, -1.55, 3.6),
        ]
    ):
        ax = fig.add_subplot(top[0, k])
        ax.imshow(
            np.arcsinh(arr / b),
            origin="lower",
            interpolation="nearest",
            extent=[2.25, -2.65, -2.55, 2.75],
            cmap=c,
            vmin=lo,
            vmax=hi,
        )
        ax.set(xlim=(1.48, -1.53), ylim=(-2.1, 0.78), xticks=[], yticks=[])
        ax.set_title(title, fontsize=12, loc="left", pad=9, fontweight="bold")
        ax.add_patch(Circle((-0.6, -1.6), 0.27, fc="none", ec="#f6bd4b", lw=1.6))
        for ang in [0, np.pi / 2, np.pi, 3 * np.pi / 2]:
            a = np.array([0.27, 0.36])
            ax.plot(
                0.0 + a * np.cos(ang), 0.05 + a * np.sin(ang), color="#d7fafb", lw=1.5
            )
        if k == 0:
            ax.text(
                0.02,
                0.5,
                "z = 6.0581",
                ha="center",
                color="white",
                fontsize=11,
                bbox=dict(
                    boxstyle="round,pad=0.18", fc="#142137", ec="none", alpha=0.85
                ),
            )
        if k:
            ax.text(
                -0.32,
                -1.32,
                "z = 6.3331",
                ha="right",
                color="#ffdc89",
                fontsize=11,
                bbox=dict(
                    boxstyle="round,pad=0.18", fc="#142137", ec="none", alpha=0.85
                ),
            )
        ax.plot([1.24, 0.74], [0.48, 0.48], lw=2, color="white")
        ax.text(0.99, 0.56, "0.5″", color="white", ha="center")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(
        0.051, 0.326, "Three lines at the same redshift", fontsize=16, fontweight="bold"
    )
    fig.text(
        0.051,
        0.294,
        "Local background removed   •   0.16″ aperture   •   dashed line at z = 6.33306",
        color="#597188",
        fontsize=10,
    )
    low = fig.add_gridspec(
        1, 3, bottom=0.10, top=0.231, left=0.086, right=0.955, wspace=0.23
    )
    spec = np.nanmean(im[:, r <= 1.6], axis=1) - np.nanmedian(
        im[:, (r > 3.5) & (r < 5.5)], axis=1
    )
    for k, (lab, key, color) in enumerate(
        [
            ("[O III] 5008 Å", "O3", "#056d74"),
            ("[O III] 4960 Å", "O3b", "#056d74"),
            ("Hα 6565 Å", "Ha", "#a84d26"),
        ]
    ):
        a = fig.add_subplot(low[0, k])
        v = (lam / (names[key] * (1 + z)) - 1) * 299792.458
        ix = abs(v) < 770
        a.spines[["top", "right"]].set_visible(False)
        a.axvline(0, color="#76899d", ls="--", lw=1)
        a.axhline(0, color="#c4d1dc")
        a.plot(v[ix], spec[ix], drawstyle="steps-mid", color=color, lw=1.7)
        a.set_xlim(-660, 660)
        a.set_title(lab, loc="left", color=color, fontsize=11, fontweight="bold", pad=7)
        a.yaxis.set_major_locator(MaxNLocator(4))
        if k == 0:
            a.set_ylabel("MJy/sr", fontsize=10)
        if k == 1:
            a.set_xlabel("Velocity relative to the candidate (km/s)", fontsize=10)
        a.tick_params(labelsize=9)
    fig.savefig("sky.png", dpi=142)


if __name__ == "__main__":
    main()
