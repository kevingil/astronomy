"""MAST byte ranges, not full multi-gigabyte mosaics."""

from common import *
from astropy.wcs import WCS
import warnings

warnings.filterwarnings("ignore", module="astropy.wcs")


def get(url, off, n):
    end = off + n - 1
    with requests.get(
        url, headers={"Range": f"bytes={off}-{end}"}, timeout=65, stream=True
    ) as r:
        if r.status_code != 206 or not r.headers["Content-Range"].startswith(
            f"bytes {off}-{end}/"
        ):
            raise ValueError((r.status_code, r.headers.get("Content-Range")))
        b = r.content
        assert len(b) == n
        return b


def head(args):
    field, t = args
    name = t["productID"].replace("-PRODUCT", "_i2d.fits")
    url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/" + name
    p = cache / (name + ".header")
    row = dict(
        field=field,
        product=name,
        url=url,
        header_sha256="",
        sci_offset="",
        width="",
        height="",
        scale="",
        x="",
        y="",
        border="",
        status="",
    )
    try:
        if not p.exists():
            p.write_bytes(get(url, 0, 172800))
        with p.open("rb") as f:
            fits.Header.fromfile(f)
            h = fits.Header.fromfile(f)
            off = f.tell()
        assert h["EXTNAME"] == "SCI" and h["BITPIX"] == -32
        w = WCS(h).celestial
        scale = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600
        x, y = w.world_to_pixel_values(*fields[field])
        width, height = h["NAXIS1"], h["NAXIS2"]
        row.update(
            header_sha256=sha(p),
            sci_offset=off,
            width=width,
            height=height,
            scale=scale,
            x=x,
            y=y,
            border=min(x, y, width - x, height - y) * scale,
            status="ok",
        )
    except Exception as e:
        row["status"] = str(e)
    print(name, str(row["border"])[:7], row["width"], row["status"], flush=True)
    return row


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        save(
            "nircam",
            list(
                pool.map(
                    head,
                    [
                        (field, t)
                        for field in fields
                        for t in read("coverage-" + field)
                        if t["instrument_name"] == "NIRCAM/IMAGE"
                        and t["energy_bandpassName"] in ("F200W", "F444W")
                    ],
                )
            ),
        )
