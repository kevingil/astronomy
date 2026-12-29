"""Evaluate the velocity parity test and visualize the toy geometry."""

from model import *


def parity(key, peaks, f, u, m):
    rows = []
    unit = peaks[1] / np.linalg.norm(peaks[1])
    perp = np.array([-unit[1], unit[0]])
    t, E = m["t"], m["theta_E"]
    for r in (0.6, 1, 1.5):
        for name, p in zip(("inner", "outer"), peaks):
            mask = (np.hypot(X - p[0], Y - p[1]) <= r) & (f > 10)
            weights = np.sqrt(f[mask])
            D = np.c_[X[mask] - p[0], Y[mask] - p[1], np.ones(mask.sum())]
            grad = np.linalg.lstsq(D * weights[:, None], weights * u[mask], rcond=None)[
                0
            ]
            jT = 1 - (E / np.linalg.norm(p)) ** t
            jR = t + (1 - t) * jT
            rows.append(
                dict(
                    sample=key,
                    region=name,
                    aperture=r,
                    radial=unit @ grad[:2],
                    tangential=perp @ grad[:2],
                    radial_lambda=jR,
                    tangential_lambda=jT,
                )
            )
    return rows


def plot(f, u, peaks, m, rows):
    fig, axs = plt.subplots(1, 3, figsize=(13.1, 4.2), layout="constrained")
    for i, ax in enumerate(axs[:2]):
        data = np.where(f > 10, u, np.nan) if i else np.arcsinh(f / 3)
        im = ax.pcolormesh(
            -X,
            Y,
            data,
            shading="nearest",
            cmap="RdBu_r" if i else "magma",
            vmin=-120 if i else 0,
            vmax=120 if i else 4,
        )
        ax.set(
            xlim=(5, -6),
            ylim=(-4, 6),
            aspect="equal",
            xlabel="East offset (arcsec)",
            ylabel="North offset (arcsec)",
        )
        col = "k" if i else "white"
        for k in ("theta_E", "radial_critical"):
            ax.add_patch(
                plt.Circle(
                    (0, 0),
                    m[k],
                    edgecolor=col,
                    linestyle="--",
                    fill=False,
                    lw=1,
                    alpha=0.7,
                )
            )
        ax.scatter(0, 0, marker="+", color=col)
        for n, (x, y) in zip(("A", "B"), peaks):
            ax.scatter(-x, y, edgecolors=col, facecolors="none", s=60, lw=1)
            ax.text(-x + 0.4, y + 0.4, n, color=col)
        if not i:
            r = m["third_radius"]
            x, y = -peaks[1] * r / np.linalg.norm(peaks[1])
            ax.scatter(-x, y, marker="x", color="cyan", s=25)
        else:
            fig.colorbar(im, ax=ax, shrink=0.65, label="km/s")
        ax.set_title("MUSE [O II] amplitude" if not i else "Doublet velocity")
    ax = axs[2]
    for key, marker, co, lab in [
        ("outer_velocity", "o", "#0267aa", "Outer B"),
        ("inner_velocity", "x", "#b03913", "Predicted A positions"),
    ]:
        xx = [(r["outer_r"], r[key]) for r in rows if r[key] != ""]
        ax.scatter(
            *np.array(xx).T, s=16, marker=marker, color=co, alpha=0.65, label=lab
        )
    ax.axvline(m["outer_cutoff"], ls="--", color="gray")
    ax.set(
        xlabel="Outer radius (arcsec)",
        ylabel="Velocity (km/s)",
        title="Radial consistency test",
    )
    ax.legend(loc="lower right", fontsize=8)
    fig.savefig(base / "diagnostic.png", dpi=145)
