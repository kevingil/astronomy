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
        np.loadtxt(BASE / f, delimiter=",") for f in ["O3.csv", "continuum.csv"]
    ]
    x, y = np.indices(cont.shape)[::-1]
    smooth = gaussian_filter(line, 1.2)
    b = np.arcsinh(np.maximum(gaussian_filter(cont, 0.8), 0) / 2)
    b = np.clip(b / np.percentile(b, 99.95), 0, 1)
    l = np.clip(np.arcsinh(np.maximum(smooth / mad(smooth) - 2, 0) / 4) / 2.3, 0, 1)
    rgb = np.clip(
        [0.025, 0.06, 0.1]
        + b[..., None] * [0.9, 0.71, 0.48]
        + l[..., None] * [0.03, 0.86, 0.91],
        0,
        1,
    )
    fig = plt.figure(figsize=(4.6, 4.6))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(rgb, origin="lower", interpolation="bicubic")
    ax.axis("off")
    for t in [1, -1]:
        ax.plot(34.32 + np.array([6, 9]) * t, [35.46] * 2, c=FG, lw=1.1)
        ax.plot([34.32] * 2, 35.46 + np.array([6, 9]) * t, c=FG, lw=1.1)
    ax.plot([5, 15], [6, 6], lw=1.7, c=FG)
    ax.text(10, 7.5, "2″", ha="center")
    ax.text(66, 5, "N ↑   E ←", ha="right", fontsize=10)
    ax.text(5, 64, "MUSE    /    [O III]", color=CYAN, weight="bold")
    save(fig, out / "field.webp")
    fig = plt.figure(figsize=(7.2, 5.4))
    fig.text(
        0.085, 0.918, "Oxygen and hydrogen at z ≈ 0.711", fontsize=16, weight="bold"
    )
    fig.text(0.085, 0.85, "16 Nov 2025", color=GOLD)
    fig.text(0.32, 0.85, "24 Nov 2025", color=CYAN)
    fig.text(0.91, 0.85, "VLT / MUSE", color=MUTE, ha="right")
    raw = read("spectra.csv")
    for a, k in enumerate(["O3", "weak", "Hb", "Hg"]):
        ax = fig.add_axes([0.1 + 0.46 * (a % 2), 0.55 - 0.36 * (a // 2), 0.375, 0.19])
        for group, col in [("0", GOLD), ("1234", CYAN)]:
            with np.errstate(invalid="ignore"):
                v, f = np.nanmean(
                    [
                        np.array(
                            [
                                (float(t["air"]), float(t["flux"]))
                                for t in raw
                                if t["line"] == k
                                and t["r"] == "3.5"
                                and t["block"] == j
                            ]
                        )
                        for j in group
                    ],
                    axis=0,
                ).T
            d = v - center(k)
            q = (abs(d) > 11) & (abs(d) < 53) & np.isfinite(f)
            b = f - np.polyval(np.polyfit(d[q], f[q], 1), d)
            ax.plot(d, b / 100, drawstyle="steps-mid", color=col, lw=1.35)
        ax.set_xlim(-10, 10)
        ax.set_xticks([-10, -5, 0, 5, 10])
        ax.set_ylim(*[(-1.35, 5.6), (-1.35, 2.5), (-1.35, 2.5), (-1.35, 2.5)][a])
        ax.axvline(0, lw=0.8, ls=":", c=FG, alpha=0.68)
        ax.axhline(0, lw=0.6, color=MUTE)
        ax.tick_params(labelsize=8)
        ax.set_title(
            ["[O III] 5008", "[O III] 4960", "Hydrogen  Hβ", "Hydrogen  Hγ"][a]
            + f"    /    {center(k):.1f} Å",
            loc="left",
            color=FG,
            fontsize=10,
            pad=7,
        )
    fig.text(
        0.51,
        0.087,
        "Offset from predicted wavelength in air (Å)",
        ha="center",
        fontsize=10,
        color=MUTE,
    )
    fig.text(
        0.51,
        0.034,
        "Aperture flux density in 10⁻¹⁸ erg s⁻¹ cm⁻² Å⁻¹   •   Vertical scales differ",
        ha="center",
        fontsize=9,
        color=MUTE,
    )
    save(fig, out / "spectra.webp")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
