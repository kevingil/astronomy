"""Use after analyze.py and optical.py, from the same scratch directory."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates
from scipy.stats import median_abs_deviation
import numpy as np
from search import read, sky

a = read()
fig, axs = plt.subplots(1, 3, figsize=(11, 5), facecolor="#0a1a29")
fig.subplots_adjust(left=0.062, right=0.98, top=0.785, bottom=0.212, wspace=0.089)
fg = "#adc8d6"
accent = "#ffbd64"


def label(x, y, s, size, color=fg, weight="normal"):
    fig.text(x, y, s, fontsize=size, color=color, weight=weight)


label(0.045, 0.91, "J232121.35+115414.9", 17, "white", "bold")
label(0.045, 0.855, "Chandra ACIS-S    /    0.5–7 keV    /    2024", 11)
label(0.687, 0.855, "CFHT MegaCam    /    r band    /    2012", 11)
center = np.array([-31.0, -137.0])
for i, ax in enumerate(axs):
    ax.set_facecolor("#10293d")
    if i < 2:
        x, y = (a[a[:, 3] == i + 1, :2] - center).T
        use = (abs(x) < 10) & (abs(y) < 9)
        n = np.count_nonzero(x * x + y * y <= 4)
        ax.scatter(x[use], y[use], s=12, c="#c4f0ff", edgecolors="none", alpha=0.85)
        ax.set_title(
            ["First four visits", "Last four visits"][i],
            loc="left",
            color="white",
            size=11,
            pad=7,
        )
        ax.set_title(f"{n} events", loc="right", color=accent, size=11, pad=7)
    else:
        im, h = fits.getdata("MegaPipe.685.204.R.MP9601a", header=True)
        north, east = np.mgrid[-8.95:9:0.1, 9.95:-10:-0.1]
        grid = np.column_stack([east.ravel(), north.ravel()]) + center
        xy = WCS(h).celestial.all_world2pix(sky.all_pix2world(grid, 1), 0)
        image = map_coordinates(im, xy.T[::-1], order=1).reshape(east.shape)
        z = (image - np.median(image)) / median_abs_deviation(
            image, axis=None, scale="normal"
        )
        cmap = LinearSegmentedColormap.from_list(
            "star", ["#061523", "#19374a", "#7abcd2", "#e7ffff"]
        )
        ax.imshow(
            np.arcsinh(z / 2),
            extent=(10, -10, -9, 9),
            origin="lower",
            cmap=cmap,
            vmin=-1,
            vmax=1.8,
            interpolation="none",
        )
        ax.set_title("Optical candidate", loc="left", color="white", size=11, pad=7)
    ax.add_patch(plt.Circle((0, 0), 2, color=accent, fill=False, lw=1.25))
    ax.set(
        aspect="equal",
        xlim=(10, -10),
        ylim=(-9, 9),
        xticks=[8, 4, 0, -4, -8],
        yticks=[-8, -4, 0, 4, 8],
    )
    ax.tick_params(colors=fg, labelsize=9, labelleft=i == 0)
    for s in ax.spines.values():
        s.set_color("#42627c")
    if not i:
        ax.set_ylabel("North offset (arcsec)", color=fg)
    ax.set_xlabel("East offset (arcsec)", color=fg)
label(
    0.046,
    0.09,
    "Each dot is one X-ray event. The circles show the same 2″ search aperture. North is up and east is left.",
    10,
    "white",
)
label(
    0.046,
    0.038,
    "NASA / CXC, PI R. Margutti     •     CFHT / MegaPipe, CADC, program 12BB06     •     The optical image uses an asinh stretch.",
    9,
)
fig.savefig("events.png", dpi=114)

# Limit the palette for the Skydex figure size budget.
from PIL import Image

with Image.open("events.png") as figfile:
    figfile.convert("RGB").quantize(192, dither=Image.Dither.NONE).save(
        "events.png", optimize=True
    )
