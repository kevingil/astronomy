"""Retrieve small sections of the Euclid deep mosaic by HTTP byte range."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np


def cut(pair):
    k, u = pair

    def fetch_range(start, end):
        for _ in range(3):
            r = requests.get(
                u, headers={"Range": f"bytes={start}-{end}"}, timeout=36, stream=True
            )
            with r:
                if r.status_code == 206 and r.headers["Content-Range"].startswith(
                    f"bytes {start}-{end}/"
                ):
                    assert len(r.content) == end - start + 1
                    return r.content
                print(k, r.status_code, r.headers.get("Content-Range"), flush=True)
        raise ValueError("No valid range response")

    b = fetch_range(0, 14399)
    h = fits.Header.fromstring(b[:5760])
    assert len(h.tostring()) == 5760 and abs(h["BITPIX"]) == 32
    center = [63.5506, -46.2075]
    x, y = WCS(h).all_world2pix([center], 0)[0].round().astype(int)
    width = h["NAXIS1"]
    hsize = 5760
    off = width * 4
    sl = 230
    y0 = y - sl
    x0 = x - sl
    print(k, x, y, h["BITPIX"], flush=True)
    dat = fetch_range(hsize + y0 * off, hsize + (y + sl) * off - 1)
    m = (
        np.frombuffer(dat, dtype=">f4" if h["BITPIX"] == -32 else ">i4")
        .reshape(2 * sl, width)[:, x0 : x + sl]
        .copy()
    )
    h["CRPIX1"] -= x0
    h["CRPIX2"] -= y0
    for col in ("CHECKSUM", "DATASUM"):
        if col in h:
            del h[col]
    out = cache / (k + ".fits")
    fits.writeto(out, m, header=h, overwrite=True)
    return dict(
        band=k,
        url=u,
        header_sha=hashlib.sha256(b[:5760]).hexdigest(),
        first=hsize + y0 * off,
        last=hsize + (y + sl) * off - 1,
        sha=hashlib.sha256(dat).hexdigest(),
        cutout=hashlib.sha256(out.read_bytes()).hexdigest(),
    )


if __name__ == "__main__":
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as p:
        rows = list(p.map(cut, [(u["key"], u["url"]) for u in read("act-tiles")]))
    if Path("act-ranges.csv").exists():
        for r, s in zip(rows, read("act-ranges"), strict=True):
            assert r["sha"] == s["sha"] and r["header_sha"] == s["header_sha"]
    else:
        save("act-ranges", rows)
