"""Read the public J0454 JWST cube with checked HTTP range requests."""

import requests, time
import csv
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

base = Path(__file__).resolve().parent
url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast%3AJWST%2Fproduct%2F"


def save(key, rows):
    with (base / (key + ".csv")).open("w") as f:
        t = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        t.writeheader()
        t.writerows(rows)


def read(name):
    return list(csv.DictReader((base / name).open()))


def digest(b):
    return hashlib.sha256(b).hexdigest()


def get(name, a, n):
    for i in range(4):
        try:
            req = requests.get(
                url + name, headers={"Range": f"bytes={a}-{a + n - 1}"}, timeout=24
            )
            req.raise_for_status()
            if (
                req.status_code != 206
                or not req.headers.get("Content-Range", "").startswith(
                    f"bytes {a}-{a + n - 1}/"
                )
                or len(req.content) != n
            ):
                raise ValueError(f"range {req.status_code} {len(req.content)}")
            return req.content
        except (requests.RequestException, ValueError):
            if i == 3 or getattr(locals().get("req"), "status_code", 0) == 404:
                raise
            time.sleep(3)


def ifu():
    name = "jw05645-o097_t097_nirspec_g395h-f290lp_s3d.fits"
    f = io.BytesIO(get(name, 0, 115200))
    p = fits.Header.fromfile(f)
    h = fits.Header.fromfile(f)
    assert h["BITPIX"] == -32 and h["EXTNAME"] == "SCI"
    n = h["NAXIS1"] * h["NAXIS2"] * h["NAXIS3"] * 4
    start = f.tell()
    step = 5600000
    bits = b"".join(get(name, start + j, min(step, n - j)) for j in range(0, n, step))
    a = (
        np.frombuffer(bits, dtype=">f4")
        .reshape(h["NAXIS3"], h["NAXIS2"], h["NAXIS1"])
        .astype("f")
    )
    w = WCS(h)
    v = w.spectral.pixel_to_world_values(np.arange(len(a))) * 1e6
    print(a.shape, np.isfinite(a).mean(), v[[0, -1]], flush=True)
    np.savez_compressed(
        base / "J0454.npz", a=a.astype("f2"), h=w.celestial.to_header().tostring(), v=v
    )
    save(
        "ifu",
        [
            {
                "url": url + name,
                "sha256": hashlib.sha256(bits).hexdigest(),
                "date": p["DATE-OBS"],
                "exp": p["EFFEXPTM"],
                "unit": h["BUNIT"],
                "start": start,
                "n": n,
            }
        ],
    )


if __name__ == "__main__":
    ifu()
