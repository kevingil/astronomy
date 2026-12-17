"""Retrieve small sections of the Euclid deep mosaic by HTTP byte range."""

from fetch import *
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np


def cut(pair, sl=200, destination=cache):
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
    center = [62.796, -48.3277] if k.startswith("SW-") else [62.8148, -48.315]
    x, y = WCS(h).all_world2pix([center], 0)[0].round().astype(int)
    width = h["NAXIS1"]
    hsize = 5760
    off = width * 4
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
    out = destination / (k + ".fits")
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
    # IRSA SIA query at 62.8148 -48.315 (COLLECTION euclid_dr1_deep_DpdMerBksMosaic).
    # Keep resolved tile URLs for exact replay. The SW pointing falls on the same tile.
    for prefix in ("", "SW-"):
        name = prefix.lower() + "ranges"
        expected = read(name)
        with ThreadPoolExecutor(4) as p:
            actual = list(
                p.map(cut, [(prefix + u["key"], u["url"]) for u in read("tiles")])
            )
        for ref, new in zip(expected, actual, strict=True):
            assert ref["band"] == new["band"]
            assert ref["sha"] == new["sha"] and ref["header_sha"] == new["header_sha"]
            if ref["cutout"] != new["cutout"]:
                print("FITS serialization changed", new["band"])
