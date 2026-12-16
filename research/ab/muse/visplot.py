from shared import *
import matplotlib.pyplot as plt
import os

f = "ne"
rows = read("ne-trials.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 6), constrained_layout=True)
for ax, ids, cen in zip(
    axes, [[224, 223, 226, 225, 296], [14, 15, 231, 236, 166]], [(108, 76), (110, 165)]
):
    a, h = fits.getdata(
        os.path.join(os.environ["S"], "ab/catalog/VIS.fits"), header=True
    )
    w = WCS(h)
    x, y = w.all_world2pix(*position(f, *cen), 0)
    ax.imshow(
        np.arcsinh(gaussian_filter(a, 0.75) / mad(a)),
        origin="lower",
        vmin=-0.6,
        vmax=4,
        cmap="gray",
    )
    for i in ids:
        t = rows[i]
        xx, yy = w.all_world2pix(float(t["ra"]), float(t["dec"]), 0)
        ax.add_patch(plt.Circle((xx, yy), 4, color="gold", fill=False, lw=1))
        ax.text(xx + 4, yy + 4, str(i), color="gold", fontsize=9)
    ax.set(xlim=(x - 60, x + 60), ylim=(y - 60, y + 60))
plt.savefig("/tmp/abvis.png", dpi=100)
