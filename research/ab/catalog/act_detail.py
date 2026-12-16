"""Inspect structure in the galaxy light. A high-pass filter can introduce residuals."""

from act_plot import *
from scipy.ndimage import maximum_filter


def detail():
    rows = [r for r in read("../muse/act-trials") if int(r["id"]) in (192, 200)]
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), layout="constrained")
    data, h = fits.getdata(cache / "ACT-VIS.fits", header=True)
    w = WCS(h)
    fine = gaussian_filter(data, 0.9)
    smooth = gaussian_filter(data, 6)
    high = fine - smooth
    model = high / np.sqrt(np.clip(smooth, 0.0001, None))
    py, px = np.indices(data.shape)
    peaks = fine == maximum_filter(fine, 5)
    out = []
    data2, h2 = fits.getdata(cache / "ACT-Q1.fits", header=True)
    w2 = WCS(h2)
    for i, r in enumerate(rows):
        a, b = w.all_world2pix([[float(r["ra"]), float(r["dec"])]], 0)[0]
        d = 0.1 * np.hypot(px - a, py - b)
        for y, x in zip(*np.where(peaks & (d < 1.6))):
            u, v = w.all_pix2world([[x, y]], 0)[0]
            out.append(
                dict(
                    trial=r["id"],
                    d_arcsec=round(d[y, x], 3),
                    ra=round(u, 8),
                    dec=round(v, 8),
                    fine=round(float(fine[y, x]), 7),
                    smooth=round(float(smooth[y, x]), 7),
                )
            )
        for j, (q, k) in enumerate(
            [
                (fine, "DR1 VIS"),
                (model, "DR1 local contrast"),
                (gaussian_filter(data2, 1.15), "Q1 VIS"),
            ]
        ):
            if j == 2:
                a, b = w2.all_world2pix([[float(r["ra"]), float(r["dec"])]], 0)[0]
                d = 0.1 * np.hypot(px - a, py - b)
            ax = axes[i, j]
            t = q[d < 5.8]
            norm = np.nanmedian(abs(t - np.nanmedian(t)))
            m = np.arcsinh((q - np.nanmedian(t)) / norm)
            ax.imshow(m, origin="lower", cmap="gray", vmin=-1.5, vmax=3.5)
            ax.add_artist(plt.Circle((a, b), 5, fill=False, color="#ffc140", lw=1.4))
            ax.set(
                xlim=(a - 55, a + 55),
                ylim=(b - 55, b + 55),
                xticks=[],
                yticks=[],
                title=k + "   •   " + r["id"],
            )
            ax.plot([a - 48, a - 38], [b - 48, b - 48], lw=2, c="white")
            ax.text(a - 43, b - 45, "1″", ha="center", color="white")
    fig.suptitle("Euclid   •   MUSE line peaks on broadband structure", fontsize=14)
    fig.savefig("act-detail.png", dpi=125)
    save("act-peaks", sorted(out, key=lambda t: (t["trial"], t["d_arcsec"])))


if __name__ == "__main__":
    detail()
