"""Explore structure along the LE3 ridge. Do not count as independent discovery trials."""

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.ndimage import shift

from spectra import (
    c,
    cache,
    center,
    fit,
    lines,
    load,
    mad,
    measure,
    np,
    profile,
    save,
    z,
)


def test(phase, data, xy, name):
    w, a, e, fac = data
    x, y = xy
    v = (w / (lines[name] * (1 + z)) - 1) * c
    on = np.flatnonzero(abs(v) <= 185)
    lo, hi = (1450, 2400) if name == "Ha" else (400, 1250)
    off = np.flatnonzero((abs(v) > lo) & (abs(v) < hi))

    def window(i):
        return (
            (np.mean(a[on + i], axis=0) - np.nanmean(a[off + i], axis=0))
            * fac[on].mean()
            * len(on)
        )

    psf = np.nanmedian(a[(abs(v) > 5800) & (abs(v) < 13200)], axis=0)
    psf = np.nan_to_num(psf - np.nanmedian(psf))
    psf /= psf.max()
    main = shift(psf, (0.61, 17.05), order=3)
    east = shift(psf, (0.61, 13.05), order=3)
    im = window(0)
    sel = (x > 0.85) & (x < 1.97) & (abs(y - 0.061) < 0.35) & np.isfinite(im)
    design = np.column_stack(
        [col[sel] for col in (psf, main, np.ones_like(x), x, y, east)]
    )
    # Compare localized excess with a linear pedestal plus two empirical PSFs.
    mats = np.linalg.pinv(design)
    grid = np.arange(1.05, 1.961, 0.05)

    def strip(img):
        return np.array(
            [
                np.nansum(img[(abs(x - l) < 0.051) & (abs(y - 0.061) < 0.15)])
                for l in grid
            ]
        )

    def val(img):
        def at(q):
            weight = np.exp(-0.5 * ((x - q) ** 2 + (y - 0.061) ** 2) / 0.075**2)
            return np.nansum(weight * img)

        return np.array(
            [(mats @ img[sel])[-1], at(1.305) - at(1.505), at(1.305) - at(1.105)]
        )

    blanks = []
    traces = []
    for i in range(-220, 221, len(on)):
        if (
            abs(i) < max(abs(off - np.mean(on))) + len(on)
            or min(off) + i < 0
            or max(off) + i >= len(w)
        ):
            continue
        control = window(i)
        if np.isfinite(control[sel]).all():
            blanks.append(val(control))
            traces.append(strip(control))
    stat = (val(im) - np.median(blanks, axis=0)) / mad(blanks, axis=0, scale="normal")
    row = dict(
        phase=phase,
        line=name,
        controls=len(blanks),
        template=stat[0],
        east_minus_saddle=stat[1],
        east_minus_inner=stat[2],
    )
    for key, trial in [("east", 1.305), ("main", 1.705)]:
        m, v, yy, shifts, spec, conv = measure(data, xy, name, 0.15, dx=trial)
        mu, width = fit(v, yy)
        samples = []
        t = np.flatnonzero(abs(v) < 370)
        for i in shifts:
            blank = spec[t + i] * conv
            if not np.isfinite(blank).all():
                continue
            try:
                samples.append(
                    fit(
                        v[t],
                        profile(v[t], max(yy[t]), mu, width / 2.355, 0)
                        + blank
                        - np.mean(blank),
                    )
                )
            except (ValueError, RuntimeError):
                continue
        row[key + "_mu"] = mu
        row[key + "_err"] = mad(samples, axis=0, scale="normal")[0]
        row[key + "_width"] = width
    return row, im


def main():
    rows = []
    fig = plt.figure(figsize=(11, 7.4), facecolor="#f7f7f2")
    gs = fig.add_gridspec(
        2,
        2,
        left=0.09,
        right=0.96,
        top=0.815,
        bottom=0.175,
        hspace=0.48,
        wspace=0.26,
        height_ratios=[1, 1.16],
    )
    fig.text(
        0.05,
        0.935,
        "J0224 west   /   The same oxygen peak in two Webb visits",
        weight="bold",
        fontsize=18,
        color="#122c3c",
    )
    fig.text(
        0.05,
        0.887,
        "The peak matches LE3 in Prieto-Jiménez et al. (2026), Fig. 10. The weaker patch lies toward the quasar.",
        fontsize=11,
        color="#33475b",
    )
    for j, (phase, program, col) in enumerate(
        [("early", "4691", "#006f82"), ("late", "4528", "#a54c2e")]
    ):
        data = load(cache / (phase + ".fits"))
        w, a, *_ = data
        xy = center(w, a, 5008.24)
        x, y = xy
        for name in ["O3", "Ha"]:
            row, im = test(phase, data, xy, name)
            rows.append(row)
            if name != "O3":
                continue
            ax = fig.add_subplot(gs[0, j])
            ax.pcolormesh(
                x, y, im, cmap="inferno", vmin=-0.03, vmax=0.41, shading="auto"
            )
            ax.set(
                xlim=(-0.24, 2.27),
                ylim=(-0.44, 0.53),
                aspect="equal",
                facecolor="#737780",
                xlabel="West of quasar (arcsec)",
            )
            ax.set_title(
                "JWST / NIRSpec   ·   " + program,
                loc="left",
                weight="bold",
                color=col,
                fontsize=11,
            )
            ax.set_yticks([-0.3, 0, 0.3])
            ax.xaxis.set_major_locator(MultipleLocator(0.5))
            if j == 0:
                ax.set_ylabel("North (arcsec)")
            for xx, lab in [(0, "QSO"), (1.305, "Patch"), (1.705, "LE3")]:
                ax.text(
                    xx,
                    0.38,
                    lab,
                    bbox=dict(
                        facecolor="#1a112b", alpha=0.77, edgecolor="none", pad=1.5
                    ),
                    color="white",
                    ha="center",
                    fontsize=9,
                    weight="bold",
                )
                ax.plot([xx, xx], [0.24, 0.32], color="white", lw=1)
            ax = fig.add_subplot(gs[1, j])
            for dx, color, lab in [
                (1.705, col, "LE3"),
                (1.305, "#655980", "Eastern patch"),
            ]:
                row, v, f, *_ = measure(data, xy, "O3", 0.15, dx=dx)
                ax.step(v, f, where="mid", lw=1.9, color=color, label=lab)
            ax.axhline(0, color="#7d848c", lw=0.65)
            ax.grid(axis="y", alpha=0.15)
            ax.set(
                xlim=(-500, 500),
                ylim=(-0.13, 0.7),
                xlabel="Velocity relative to z = 6.52109 (km/s)",
            )
            ax.legend(frameon=False, loc="upper right", fontsize=9)
            if j == 0:
                ax.set_ylabel("Flux per channel¹")
            ax.spines[["top", "right"]].set_visible(False)
    fig.text(
        0.05,
        0.069,
        "¹ Units of 10⁻¹⁸ erg s⁻¹ cm⁻² in a 0.15″ radius. Maps show [O III] λ5008 within ±185 km/s. Gray marks missing coverage.",
        fontsize=9.5,
        color="#31465d",
    )
    fig.text(
        0.05,
        0.035,
        "MAST  /  JWST programs 4691 and 4528    •    Same map stretch, quasar core saturated for display    •    Research only",
        fontsize=9,
        color="#31465d",
    )
    fig.savefig("west.png", dpi=148)
    fig.savefig(cache / "west.pdf")
    save("structure.csv", rows)


if __name__ == "__main__":
    main()
