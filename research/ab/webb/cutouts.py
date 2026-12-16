"""Retain 12 arcseconds around the strongest blind continuum maximum, in both bands."""

from imaging import *

peak = max(read("../alma/broad"), key=lambda v: float(v["score"]))
ra, dec = float(peak["ra"]), float(peak["dec"])


def cut(row):
    product = row["product"]
    url = row["url"]
    p = cache / (product + ".header")
    assert sha(p) == row["header_sha256"]
    with p.open("rb") as f:
        fits.Header.fromfile(f)
        h = fits.Header.fromfile(f)
        off = f.tell()
    wcs = WCS(h).celestial
    x, y = wcs.world_to_pixel_values(ra, dec)
    half = int(6 / float(row["scale"]))
    y0 = int(y) - half
    x0 = int(x) - half
    print(product, x, y, x0, y0, flush=True)
    rows = []

    def grab(ext, off, n):
        p = cache / f"{product}.{off}.{n}"
        if not p.exists():
            p.write_bytes(get(url, off, n))
        rows.append(
            dict(
                product=product,
                ext=ext,
                offset=off,
                n_bytes=n,
                sha256=sha(p),
                x0=x0,
                y0=y0,
            )
        )
        return p

    for i in range(5):
        w, hgt = h["NAXIS1"], h["NAXIS2"]
        ext = h["EXTNAME"]
        assert h["BITPIX"] in (-32, 32)
        if ext in ("SCI", "WHT"):
            assert h["BITPIX"] == -32
            p = grab(ext, off + 4 * w * y0, 4 * w * (2 * half + 1))
            data = np.memmap(p, dtype=">f4", mode="r").reshape(-1, w)[
                :, x0 : x0 + 2 * half + 1
            ]
            print(
                product,
                ext,
                np.isfinite(data).mean(),
                np.nanmedian(data),
                data[half, half],
                flush=True,
            )
            np.save(cache / (product + "." + ext), data)
        if ext == "WHT":
            break
        size = 4 * w * hgt * h.get("NAXIS3", 1)
        off += ((size + 2879) // 2880) * 2880
        with grab("header", off, 28800).open("rb") as f:
            h = fits.Header.fromfile(f)
            off += f.tell()
    assert ext == "WHT"
    return rows


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        save(
            "ranges",
            [
                r
                for group in pool.map(
                    cut, [t for t in read("nircam") if "-o001_" in t["product"]]
                )
                for r in group
            ],
        )
