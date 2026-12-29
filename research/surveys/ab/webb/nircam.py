"""Registered cutouts and empirical aperture diagnostics. No PSF correction."""

from cutouts import *
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates


def aperture(d, pos, scale):
    x, y = pos
    h = int(0.7 / scale) + 1
    a, b = int(y) - h, int(x) - h
    patch = d[a : a + 2 * h + 1, b : b + 2 * h + 1]
    i, j = np.indices(patch.shape)
    r = np.hypot(j + b - x, i + a - y) * scale
    sky = np.nanmedian(patch[(r >= 0.4) & (r < 0.65)])
    return np.sum(patch[r < 0.18] - sky)


def load(t):
    prod = t["product"]
    band = prod.split("-")[-1].split("_")[0].upper()
    with (cache / (prod + ".header")).open("rb") as f:
        fits.Header.fromfile(f)
        hdr = fits.Header.fromfile(f)
    w = WCS(hdr).celestial
    x0, y0 = int(t["x0"]), int(t["y0"])
    sci, wt = [np.load(cache / (prod + "." + k + ".npy")) for k in ["SCI", "WHT"]]
    data = np.where((wt > 0) & np.isfinite(wt), sci, np.nan)
    assert hdr["BUNIT"] == "MJy/sr"
    return band, w, x0, y0, data, wt, hdr["PIXAR_SR"] * 1e12


def run():
    rows = []
    locs = [("MFS", ra, dec)]
    for n, t in enumerate(read("../alma/candidate-peaks")[:3]):
        locs.append((["CO A", "CO B", "East"][n], float(t["ra"]), float(t["dec"])))
    for t in read("catalog"):
        if (
            t["id"] in ("61783", "61782", "55072", "54362", "108121")
            and t["field"] == "UDS16442"
        ):
            locs.append((t["id"], float(t["ra"]), float(t["dec"])))
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 5.4), layout="constrained")
    for a, t in zip(axes, [t for t in read("ranges") if t["ext"] == "SCI"]):
        band, w, x0, y0, d, wt, convert = load(t)
        scale = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600

        def pix(ra, dec):
            return np.array(w.world_to_pixel_values(ra, dec)) - np.array([x0, y0])

        xx, yy = pix(ra, dec)
        controls = []
        for dx in np.arange(-4.8, 5, 0.45):
            for dy in np.arange(-4.8, 5, 0.45):
                if np.hypot(dx, dy) > 2.2:
                    controls.append(
                        aperture(d, (xx + dx / scale, yy + dy / scale), scale) * convert
                    )
        noise = 1.4826 * np.nanmedian(np.abs(controls - np.nanmedian(controls)))
        for lab, x, y in locs:
            i, j = pix(x, y)
            val = aperture(d, (i, j), scale) * convert
            rows.append(
                dict(
                    band=band,
                    position=lab,
                    ra=x,
                    dec=y,
                    x=i + x0,
                    y=j + y0,
                    scale=scale,
                    flux_uJy=val,
                    scatter_uJy=noise,
                    ncontrols=np.isfinite(controls).sum(),
                    wht=wt[round(j), round(i)],
                )
            )
            print(band, lab, round(val, 4), round(noise, 4))
        y, x = np.mgrid[-2:2:400j, 2:-2:400j]
        u, v = pix_array = w.world_to_pixel_values(
            ra + x / (np.cos(np.deg2rad(dec)) * 3600), dec + y / 3600
        )
        cut = map_coordinates(d, [v - y0, u - x0], order=1)
        bg = np.nanmedian(d)
        a.imshow(
            np.arcsinh((cut - bg) / 0.05),
            extent=(2, -2, -2, 2),
            origin="lower",
            cmap="magma",
            vmin=-1.2,
            vmax=np.nanmax(np.arcsinh((cut - bg) / 0.05)),
        )
        for lab, lon, lat in locs[:4]:
            dx, dy = xy(lon, lat, ra, dec)
            if lab == "MFS":
                a.plot(dx, dy, "+", color="white", ms=12, mew=1.4)
            else:
                a.plot(dx, dy, "o", color="cyan", mfc="none", ms=9, mew=1.1)
        a.set(
            xlabel="East offset (arcsec)",
            ylabel="North offset (arcsec)",
            title="JWST / NIRCam  " + band,
        )
    fig.suptitle("AS2UDS0116.0    •    +  ALMA continuum     ○  107 GHz line peaks")
    fig.savefig(base / "comparison.png", dpi=165)
    save("apertures", rows)


if __name__ == "__main__":
    run()
