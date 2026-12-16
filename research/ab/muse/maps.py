"""Reconstruct line maps and velocity slices from the original SODA cubes."""

from vet import *
import matplotlib.pyplot as plt


def maps(f, z, lines):
    byband = {}
    for name in lines:
        c = air(rest[name] * (1 + z))
        k = next(k for k in bands if k <= c < k + 750)
        byband.setdefault(k, []).append((name, c))
    results = {}
    for k, targets in byband.items():
        for j, (dx, dy) in enumerate(offsets(f)):
            v, a, w = openblock(f, j, k)
            for name, c in targets:
                d = v - c
                width = 7 if name == "O2" else 5
                side = (abs(d) > 10) & (abs(d) < 21)
                sel = abs(d) <= width
                signal = a[sel] - np.nanmedian(a[side], axis=0)
                m = np.stack(
                    [signal.sum(axis=0), (signal * d[sel, None, None]).sum(axis=0)]
                )
                results.setdefault(name, []).append(
                    shift(m, (0, -dy, -dx), order=1, prefilter=False, cval=np.nan)
                )
    return {name: np.stack(v) for name, v in results.items()}


def plot(f, z, lines, ids, cen):
    data = maps(f, z, lines)
    co = np.load(f + "-continuum.npz")
    cont = np.nanmedian(
        [
            shift(co[str(j)], (-dy, -dx), order=1)
            for j, (dx, dy) in enumerate(offsets(f))
        ],
        axis=0,
    )
    x0, y0 = cen
    rows = read(f + "-trials.csv")
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), constrained_layout=True)
    for ax, name in zip(axes.flat, ["continuum", *lines, "velocity"]):
        if name == "continuum":
            a = cont
        elif name == "velocity":
            b, c = data[lines[0]].mean(axis=0)
            a = np.where(
                b > mad(b) * 5, c / b * 299792 / air(rest[lines[0]] * (1 + z)), np.nan
            )
        else:
            a = data[name].mean(axis=0)[0]
        if name == "velocity":
            ax.imshow(a, vmin=-160, vmax=160, cmap="RdBu_r", origin="lower")
        else:
            ax.imshow(
                np.arcsinh(a / mad(a)), cmap="magma", origin="lower", vmin=-1, vmax=6
            )
        ax.set(xlim=(x0 - 30, x0 + 30), ylim=(y0 - 30, y0 + 30), title=name)
        for i in ids:
            x = int(rows[i]["x"])
            y = int(rows[i]["y"])
            ax.add_patch(plt.Circle((x, y), 3.5, color="cyan", fill=False, lw=0.8))
            ax.text(x + 3, y + 3, str(i), color="cyan", fontsize=8)
    plt.savefig(f + "-" + str(ids[0]) + ".png", dpi=108)


if __name__ == "__main__":
    plot("ne", 0.40910, ["O3", "weak", "Hb", "Ha"], [223, 224, 226, 225], (106, 78))
    plot("ne", 0.43098, ["O2", "O3", "Hb", "weak"], [14, 236, 231, 15], (111, 167))
