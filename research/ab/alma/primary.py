from concurrent.futures import ThreadPoolExecutor

from discover import read, save
from mfs import fetch


def run():
    items = [
        dict(t, name=t["name"] + "-pb")
        for t in read("links")
        if ".mfs.I.pb.fits.gz" in t["url"] and t["name"].startswith("UDS16442")
    ]
    with ThreadPoolExecutor(2) as pool:
        save("primary", list(pool.map(fetch, items)))


if __name__ == "__main__":
    run()


def gains():
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    from discover import cache

    z = max(read("broad"), key=lambda t: float(t["score"]))
    rows = []
    for t in read("primary"):
        a, h = fits.getdata(cache / (t["name"] + "-mfs.fits"), header=True)
        a = a.squeeze()
        x, y = WCS(h).celestial.all_world2pix([[float(z["ra"]), float(z["dec"])]], 0)[0]
        radius = 23 / 3600 / h["CDELT2"]
        phi = np.linspace(0, np.pi * 2, 721)
        xx = np.rint(h["CRPIX1"] - 1 + radius * np.cos(phi)).astype(int)
        yy = np.rint(h["CRPIX2"] - 1 + radius * np.sin(phi)).astype(int)
        rows.append(
            dict(
                name=t["name"], at_peak=a[round(y), round(x)], min_at_23=a[yy, xx].min()
            )
        )
    save("gains", rows)


if __name__ == "__main__":
    gains()
