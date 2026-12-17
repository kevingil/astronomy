"""Render measured oxygen, continuum and spectra. North up, east left."""

from measure import *
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from PIL import Image
import io

DARK = "#08121c"
FG = "#f6f3eb"
GOLD = "#ffce75"
CYAN = "#64e9e2"
MUTE = "#a7bdc9"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": FG,
        "axes.labelcolor": MUTE,
        "axes.facecolor": DARK,
        "figure.facecolor": DARK,
        "axes.edgecolor": "#33475a",
        "xtick.color": MUTE,
        "ytick.color": MUTE,
    }
)


def save(fig, path):
    buf = io.BytesIO()
    fig.savefig(buf, dpi=150)
    Image.open(buf).convert("RGB").save(path, quality=90, method=6)


def draw(out):
    line, cont = [
        np.loadtxt(BASE / f, delimiter=",") for f in ["oxygen.csv", "continuum.csv"]
    ]
    smooth = gaussian_filter(line, 1.1)
    background = np.arcsinh(np.maximum(gaussian_filter(cont, 0.7), 0) / 3)
    b = np.clip(background / np.percentile(background, 99.95), 0, 1)
    l = np.clip(np.arcsinh(np.maximum(smooth / mad(smooth) - 2.3, 0) / 7) / 3, 0, 1)
    rgb = np.clip(
        [0.025, 0.06, 0.1]
        + b[..., None] * [0.91, 0.72, 0.49]
        + l[..., None] * [0.03, 0.86, 0.91],
        0,
        1,
    )
    fig = plt.figure(figsize=(4.6, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(
        rgb, origin="lower", interpolation="bicubic", extent=(86.5, 196.5, 46.5, 156.5)
    )
    ax.axis("off")
    for label, (x, y) in points.items():
        ax.add_patch(plt.Circle((x, y), 4, ec=FG, fc="none", lw=1.2))
        ax.text(x - 10, y + 4, label, color=FG, weight="bold", fontsize=13)
    ax.plot([95, 120], [56, 56], lw=1.6, c=FG)
    ax.text(107.5, 58, "5″", ha="center")
    ax.text(190, 53, "N ↑   E ←", ha="right", fontsize=10)
    ax.text(94, 146, "MUSE    /    [O II]", color=CYAN, weight="bold")
    save(fig, out / "field.webp")
    fig = plt.figure(figsize=(7.2, 5.3))
    fig.text(0.085, 0.915, "Two peaks in oxygen light", fontsize=17, weight="bold")
    fig.text(
        0.085,
        0.852,
        "Four nights with VLT / MUSE     •     z ≈ 0.9219",
        color=MUTE,
        fontsize=11,
    )
    raw = read("spectra.csv")
    for a, k in enumerate(["O2", "Hb"]):
        ax = fig.add_axes([0.10 + 0.48 * a, 0.215, 0.39, 0.51])
        for label, col in [("A", CYAN), ("B", GOLD)]:
            v, f = np.mean(
                [
                    np.array(
                        [
                            (float(t["air"]), float(t["flux"]))
                            for t in raw
                            if t["region"] == label
                            and t["block"] == j
                            and t["line"] == k
                            and t["ap"] == "fixed"
                        ]
                    )
                    for j in "0123"
                ],
                axis=0,
            ).T
            c = 7163.8 if a == 0 else air(4862.68 * 1.92191)
            f -= np.median(f[(abs(v - c) > 14) & (abs(v - c) < 40)])
            f /= np.max(f[abs(v - c) < 6])
            ax.plot(v, f, drawstyle="steps-mid", color=col, lw=1.6, label=label)
        for vref in [7161.1, 7166.5] if not a else [c]:
            ax.axvline(vref, lw=0.8, ls=":", c=FG, alpha=0.55)
        ax.set(xlim=((7151, 7177) if not a else (9325, 9350)), ylim=(-0.45, 1.27))
        ax.set_xticks([7155, 7165, 7175] if not a else [9330, 9340, 9350])
        ax.tick_params(labelsize=9)
        ax.axhline(0, lw=0.6, color=MUTE)
        ax.set_title(
            ["[O II] doublet", "Hydrogen  Hβ"][a],
            loc="left",
            color=FG,
            fontsize=11,
            pad=9,
        )
        if not a:
            ax.legend(loc="upper right", frameon=False, fontsize=9, handlelength=1)
            ax.set_ylabel("Relative intensity", fontsize=10)
    fig.text(
        0.53,
        0.101,
        "Observed wavelength in air (Å)",
        ha="center",
        fontsize=10,
        color=MUTE,
    )
    fig.text(
        0.53,
        0.036,
        "Each profile is scaled to its own peak. Dotted lines mark the predicted wavelengths.",
        ha="center",
        fontsize=8.5,
        color=MUTE,
    )
    save(fig, out / "spectra.webp")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
