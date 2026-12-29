"""Figures drawn from archived line measurements and the two independent inversions."""

from invert import *
import matplotlib.pyplot as plt
from matplotlib import patches
from matplotlib.lines import Line2D
from matplotlib.colors import LinearSegmentedColormap
from pathlib import Path
import io
from PIL import Image

dark = "#08131F"
ink = "#F3F3E9"
blue = "#62E5DC"
gold = "#FFD286"
soft = "#AFC3D4"
muted = "#1F3244"
plt.rcParams.update(
    {
        "figure.facecolor": dark,
        "axes.facecolor": dark,
        "text.color": ink,
        "axes.labelcolor": soft,
        "xtick.color": soft,
        "ytick.color": soft,
        "axes.edgecolor": muted,
        "font.family": "DejaVu Sans",
    }
)
palette = LinearSegmentedColormap.from_list(
    "oxy", ["#050b13", "#102739", "#116570", "#18acac", "#70e1cc", "#f3f9cd"]
)
palette.set_bad("#334152")


def lab(f, x, y, t, size=12, c=ink, **kw):
    f.text(x, y, t, fontsize=size, color=c, va="top", **kw)


def rule(f, h):
    f.add_artist(
        Line2D([0.04, 0.96], [h, h], color=muted, lw=1.1, transform=f.transFigure)
    )


def drawmap(ax, m, cmap=palette, lo=2, hi=215):
    ax.imshow(
        m,
        origin="lower",
        extent=[x.min() - 0.1, x.max() + 0.1, y.min() - 0.1, y.max() + 0.1],
        interpolation="nearest",
        cmap=cmap,
        vmin=lo,
        vmax=hi,
    )
    ax.set(xlim=(-5, 7.4), ylim=(-5.4, 7), xticks=[], yticks=[])


def markers(ax):
    for c, pos, n, delta in [(blue, A, "A", (-1.0, 0.4)), (gold, B, "B", (-1.0, 0.6))]:
        ax.add_patch(patches.Circle(pos, 0.55, edgecolor=c, lw=1.3, facecolor="none"))
        ax.text(*(pos + delta), n, color=c, fontsize=13, weight="bold", ha="center")
    ax.plot(0, 0, "+", ms=9, mew=1.6, color=ink)


def scale(ax, a, b, length, title):
    ax.plot([a, a + length], [b, b], lw=2, color=ink)
    ax.text(a + length / 2, b + 0.22 * length, title, color=ink, ha="center", size=10)


def finish(f, key):
    buf = io.BytesIO()
    f.savefig(buf, format="png", dpi=125)
    out = Image.open(buf).convert("RGB")
    out.save(key + ".png", optimize=True)
    plt.close(f)


labels = {
    "outer": "Outer arc only",
    "extended": "Flexible lens",
    "strongmass": "Heavier galaxies",
    "tied": "Peak alignment imposed",
}


def compare(key):
    rec = np.load(str(scratch) + "/j41-" + key + ".npz")
    f = plt.figure(figsize=(15.6, 8.5))
    lab(
        f,
        0.04,
        0.955,
        "SPT–CL J0411−4819     /     VLT · MUSE",
        13,
        blue,
        family="monospace",
    )
    lab(f, 0.96, 0.955, labels[key].upper(), 13, gold, ha="right", family="monospace")
    lab(f, 0.038, 0.878, "Could these be two views of one galaxy?", 29, weight="bold")
    lab(
        f,
        0.04,
        0.79,
        "Oxygen emission at z ≈ 0.922   •   Separate areas of sky, reconstructed through a shared lens model.",
        15,
        soft,
    )
    for j, (title, tone) in enumerate(
        [("Observed sky", ink), ("From region A", blue), ("From region B", gold)]
    ):
        L = 0.04 + j * 0.315
        lab(f, L, 0.704, title, 17, tone, weight="bold")
        ax = f.add_axes([L, 0.128, 0.29, 0.532])
        if not j:
            drawmap(ax, F[0])
            markers(ax)
            for val in [0.95, 2.05]:
                ax.plot(
                    [-6, 8],
                    [val * 2**0.5 + 6, val * 2**0.5 - 8],
                    ls=(0, (3, 5)),
                    color="#f4f6e9",
                    alpha=0.50,
                    lw=0.9,
                )
            scale(ax, -4.25, -4.6, 2.0, "2″")
            ax.text(6.9, -4.6, "N ↑    E ←", size=10, ha="right", color=ink)
        else:
            k = "AB"[j - 1]
            mask = rec[k + "cov"] > 0.32
            vals = np.ma.array(rec[k], mask=~mask)
            # One common source grid and identical brightness scale. Never shift maxima into alignment.
            w = 19.5 * 0.09
            ax.imshow(
                vals,
                extent=(-w, w, -w, w),
                origin="lower",
                interpolation="nearest",
                cmap=palette,
                vmin=2,
                vmax=215,
            )
            ax.set(xlim=(-1.25, 1.25), ylim=(-1.25, 1.25), xticks=[], yticks=[])
            for a in np.arange(-1.0, 1.01, 0.5):
                ax.axvline(a, lw=0.45, color="white", alpha=0.13)
                ax.axhline(a, lw=0.45, color="white", alpha=0.13)
            scale(ax, -1.09, -1.08, 5 / 8.06466, "5 kpc")
    rule(f, 0.097)
    lab(
        f,
        0.04,
        0.067,
        "Dashed lines bound the excluded strip. Gray marks low coverage. Both reconstructions show ionized gas at the same scale. The stellar shape is unknown.",
        11.8,
        soft,
    )
    finish(f, key)


def pathfig():
    f = plt.figure(figsize=(15.6, 8.5))
    lab(
        f,
        0.04,
        0.955,
        "SPT–CL J0411−4819     /     OXYGEN DOUBLET",
        13,
        blue,
        family="monospace",
    )
    lab(
        f,
        0.04,
        0.87,
        "The gas changes velocity along a faint bridge",
        28,
        weight="bold",
    )
    lab(
        f,
        0.04,
        0.784,
        "Both pairs of nights trace a similar pattern. Lensing or a continuous gas structure could produce it.",
        15,
        soft,
    )
    rows = read("path.csv")
    points = np.array([[float(row[k]) for k in ["west", "north"]] for row in rows])
    dist = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    ax = f.add_axes([0.04, 0.155, 0.305, 0.56])
    drawmap(
        ax,
        np.where(F[2] > 22, U[2], np.nan),
        plt.get_cmap("RdBu_r").with_extremes(bad="#09121b"),
        -120,
        120,
    )
    ax.plot(*points.T, color=ink, ms=4, ls=":", lw=1.5, marker="o", mec=dark, mew=0.7)
    markers(ax)
    scale(ax, -4.25, -4.6, 2.0, "2″")
    ax = f.add_axes([0.423, 0.26, 0.53, 0.395])
    for c, marker, label, j in [
        (blue, "o", "21–22 Oct 2025", 0),
        (gold, "s", "24–25 Oct 2025", 1),
    ]:
        ax.plot(
            dist,
            [float(t[f"v{j}"]) for t in rows],
            marker=marker,
            ms=7 if not j else 5,
            lw=2,
            c=c,
            label=label,
        )
    for i, k in [(0, "A"), (10, "B")]:
        ax.axvline(dist[i], color=soft, lw=0.8, ls=":")
        ax.text(dist[i] + 0.16, 83, k, fontsize=15, weight="bold")
    ax.axhline(0, c=soft, lw=0.8)
    ax.grid(axis="y", color=muted)
    ax.set(
        xlabel="Distance along the marked path (arcsec)",
        ylabel="Velocity relative to z = 0.9219 (km/s)",
        ylim=(-149, 130),
    )
    ax.legend(frameon=False, loc="lower right", fontsize=12)
    lab(
        f,
        0.42,
        0.717,
        "Blue approaches us relative to the peaks. Red recedes.",
        13,
        soft,
    )
    rule(f, 0.105)
    lab(
        f,
        0.04,
        0.075,
        "Selected apertures overlap at MUSE resolution. The path was chosen after viewing the map. A smooth velocity curve cannot prove a physical link.",
        11.5,
        soft,
    )
    finish(f, "velocity")


if __name__ == "__main__":
    for k in labels:
        compare(k)
    pathfig()
