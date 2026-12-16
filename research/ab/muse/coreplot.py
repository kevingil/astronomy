from maps import *
import os

f = "core"
rows = read(f + "-trials.csv")
a, h = fits.getdata(
    os.path.join(os.environ["S"], "ab/catalog/SW-VIS.fits"), header=True
)
w = WCS(h)
x0, y0 = 143, 108
ids = [189, 190, 188, 186, 187]
p = (slice(y0 - 45, y0 + 45), slice(x0 - 45, x0 + 45))
ra, dec = position(f, *np.mgrid[:206, :206][::-1])
x, y = w.all_world2pix(ra, dec, 0)
from scipy.ndimage import map_coordinates

vis = map_coordinates(gaussian_filter(a, 0.8), [y, x], order=1)
fig, axes = plt.subplots(2, 2, figsize=(10, 9), constrained_layout=True)
b = maps(f, 0.92185, ["O2"])["O2"]
o = b[:, 0].mean(axis=0)
vel = b[:, 1].mean(axis=0) / o * 299792 / 7163


def show(ax, m, title):
    if title == "Velocity":
        ax.imshow(
            np.where(o > mad(o) * 6, m, np.nan),
            origin="lower",
            vmin=-150,
            vmax=150,
            cmap="RdBu_r",
        )
    else:
        ax.imshow(
            np.arcsinh(m / mad(m)), cmap="magma", vmin=-0.6, vmax=5.5, origin="lower"
        )
    ax.set(title=title, xlim=(x0 - 48, x0 + 48), ylim=(y0 - 48, y0 + 48))
    for i in ids:
        t = rows[i]
        cx = int(t["x"])
        cy = int(t["y"])
        ax.text(cx + 1, cy + 1, str(i), color="cyan", fontsize=8)


for ax, im, title in zip(
    axes.flat, [vis, o, vis, vel], ["VIS", "O2", "VIS + O2", "Velocity"]
):
    show(ax, im, title)
axes[1, 0].contour(o / mad(o), levels=[5, 12, 35, 75], colors="cyan", linewidths=0.7)
plt.savefig("/tmp/abc.png", dpi=98)
