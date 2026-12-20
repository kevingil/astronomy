from vet import *
import matplotlib.pyplot as plt
from scipy.optimize import least_squares


def line_image(k, c):
    ims = []
    bg = []
    for j, (dx, dy) in enumerate(offsets("act")):
        with fits.open(cache / f"act-{j}-{k}.fits") as hd:
            a = hd["DATA"].data
            v = (
                WCS(hd["DATA"].header).spectral.pixel_to_world_values(np.arange(len(a)))
                * 1e10
            )
            side = (abs(v - c) > 11) & (abs(v - c) < 35)
            co = np.nanmedian(a[side], axis=0)
            line = abs(v - c) < (6 if k in ["O2", "red"] else 3.5)
            for dest, m in [(bg, co), (ims, np.nanmean(a[line], axis=0) - co)]:
                dest.append(shift(m, (-dy, -dx), order=1, cval=np.nan, prefilter=False))
    return np.nanmedian(ims, axis=0), np.nanmedian(bg, axis=0)


def show():
    d = np.load("act-continuum.npz")
    co = np.nanmedian(
        [
            shift(d[str(j)], (-dy, -dx), order=1, cval=np.nan)
            for j, (dx, dy) in enumerate(offsets("act"))
        ],
        axis=0,
    )
    fig, axes = plt.subplots(2, 3, figsize=(10, 7), constrained_layout=True)
    for name, ax in zip(["continuum", "O3", "weak", "Hb", "Hg", "O2"], axes.flat):
        if name == "continuum":
            m = co
        else:
            if not (cache / f"act-4-{name}.fits").exists():
                continue
            c = air(rest[name] * 1.710793)
            m, _ = line_image(name, c)
        b = gaussian_filter(np.nan_to_num(m), 1.1)
        b /= mad(b[45:155, 30:155])
        peak = b[113:124, 107:118]
        print(
            name,
            b[118, 112],
            peak.max(),
            np.array(np.unravel_index(peak.argmax(), peak.shape))[::-1] + [107, 113],
        )
        ax.imshow(
            np.arcsinh(b),
            vmin=-1,
            vmax=5 if name == "continuum" else 3,
            cmap="magma",
            origin="lower",
        )
        ax.set(xlim=(82, 142), ylim=(88, 148), title=name)
        ax.add_patch(plt.Circle((112, 118), 4, ec="cyan", fc="none"))
    plt.savefig("/tmp/actline.png", dpi=88)


if __name__ == "__main__":
    show()
