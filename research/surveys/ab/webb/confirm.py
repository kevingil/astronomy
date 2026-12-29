"""Sample each archival ALMA image at the unrelated study's blind peak."""

from archive import *
from scipy.ndimage import map_coordinates


def measure(t):
    p = cache / t["url"].split("/")[-1]
    result = dict(
        **t,
        sha256="",
        GHz="",
        bmaj="",
        bmin="",
        center_uJy="",
        noise_uJy="",
        local_snr="",
        n_beams="",
        max_offset="",
        status="",
    )
    try:
        result["sha256"] = download(t["url"], p)
        with fits.open(p) as h:
            hdr = h[0].header
            d = h[0].data.squeeze()
            assert d.ndim == 2 and hdr["BUNIT"].lower() == "jy/beam"
            w = WCS(hdr).celestial
            x, y = w.world_to_pixel_values(ra, dec)
            scale = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600
            iy, ix = np.indices(d.shape)
            a = hdr["BMAJ"] * 3600
            b = hdr["BMIN"] * 3600
            rad = np.hypot(ix - x, iy - y) * scale
            ann = (rad > max(2.0, 2 * a)) & (rad < max(6.0, 6 * a)) & np.isfinite(d)
            center = map_coordinates(d, [[y], [x]], order=1)[0] * 1e6
            noise = 1.4826 * np.median(np.abs(d[ann] - np.median(d[ann]))) * 1e6
            count = ann.sum() * scale**2 / (np.pi * a * b / (4 * np.log(2)))
            peak = rad.ravel()[np.nanargmax(np.where(rad <= max(0.4, a), d, np.nan))]
            result.update(
                GHz=round(hdr["CRVAL3"] / 1e9, 5),
                bmaj=round(a, 4),
                bmin=round(b, 4),
                center_uJy=round(float(center), 3),
                noise_uJy=round(float(noise), 3),
                local_snr=round(float(center / noise), 3),
                n_beams=round(count, 2),
                max_offset=round(peak, 3),
                status="ok",
            )
    except Exception as e:
        result["status"] = repr(e)[:100]
    print(
        result["target"],
        result["GHz"],
        result["local_snr"],
        result["status"],
        flush=True,
    )
    return result


if __name__ == "__main__":
    files = [t for t in read("maps") if t["url"].endswith(".mfs.I.pbcor.fits")]
    print(sum(int(r["bytes"]) for r in files), flush=True)
    with ThreadPoolExecutor(4) as pool:
        save("confirm", list(pool.map(measure, files)))
