"""Optional full detector audit for J0454. See detector-requirements.txt."""

import csv
import hashlib
import io
import time
from pathlib import Path

import requests
from astropy.io import fits

base = Path(__file__).resolve().parent

url = "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast%3AJWST%2Fproduct%2F"


def read(f):
    with (base / f).open() as h:
        return list(csv.DictReader(h))


def save(f, rows):
    if not rows:
        return
    with (base / f).open("w") as h:
        out = csv.DictWriter(h, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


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


def headers(name):
    b = get(name, 0, 57600)
    fp = io.BytesIO(b)
    p = fits.Header.fromfile(fp)
    h = fits.Header.fromfile(fp)
    return p, h, fp.tell(), digest(b)


import numpy as np


def block(h):
    return (
        (
            np.prod([h[f"NAXIS{i + 1}"] for i in range(h["NAXIS"])])
            * abs(h["BITPIX"])
            // 8
            + 2879
        )
        // 2880
    ) * 2880


import asdf, gwcs, stdatamodels.jwst.datamodels
import warnings
from concurrent.futures import ThreadPoolExecutor


def one(task):
    target, j, det = task
    if target == "J0454":
        n = f"jw05645097001_02101_{j:05d}_nrs{det}_cal.fits"
        ra, dec, z = 73.50727460207199, -44.809109795622206, 6.33256071
    p, h, start, head = headers(n)
    records = []

    def data(ext, offset, length):
        b = get(n, offset, length)
        records.append(
            dict(
                target=target,
                exp=j,
                det=det,
                name=n,
                url=url + n,
                plane=ext,
                start=offset,
                n=length,
                sha=digest(b),
                head=head,
                ver=p["CAL_VER"],
                ctx=p["CRDS_CTX"],
            )
        )
        return b

    hd = {}
    for k in range(17):
        key = h["EXTNAME"]
        hd[key] = (start, h)
        if key == "ASDF":
            break
        start += block(h)
        fp = io.BytesIO(get(n, start, 8640))
        h = fits.Header.fromfile(fp)
        start += fp.tell()
    print(n, p["CAL_VER"], hd.keys(), flush=True)

    def plane(key):
        off, a = hd[key]
        assert a["NAXIS1"] == a["NAXIS2"] == 2048 and abs(a["BITPIX"]) == 32
        b = data(key, off, 2048**2 * 4)
        t = np.frombuffer(b, dtype=">f4" if a["BITPIX"] == -32 else ">i4").reshape(
            2048, 2048
        )
        if key == "DQ":
            t = (t.astype("i8") + a.get("BZERO", 0)).astype("u4")
        return t

    lam = plane("WAVELENGTH")
    rest = [0.486268, 0.4960295, 0.500824] if det == 1 else [0.656461]
    use = np.any([abs(lam / (r * (1 + z)) - 1) < 0.007 for r in rest], axis=0)
    y, x = np.nonzero(use)
    print(n, "selected", len(y), flush=True)
    ofs, header = hd["ASDF"]
    raw = data("ASDF", ofs, header["NAXIS1"])
    with asdf.open(io.BytesIO(raw), lazy_load=False) as d:
        t = d.tree["meta"]["wcs"]
        print(n, t.available_frames, flush=True)
        u, v, w = t(x.astype(float), y.astype(float))
    print(
        n,
        "wcs",
        np.nanmedian(u),
        np.nanmedian(v),
        np.nanmedian(w),
        np.nanmedian(lam[y, x]),
        flush=True,
    )
    e = (u - ra) * np.cos(np.deg2rad(dec)) * 3600
    north = (v - dec) * 3600
    keep = np.hypot(e, north) < 1.15
    x, y = x[keep], y[keep]
    print(
        n,
        "detector target pixels",
        len(x),
        np.nanmax(abs(w[keep] - lam[y, x])),
        flush=True,
    )
    assert len(x) > 50 and np.nanmedian(abs(w[keep] - lam[y, x])) < 0.0001
    arr = dict(
        x=x,
        y=y,
        e=e[keep],
        n=north[keep],
        w=lam[y, x],
        w_gwcs=w[keep],
        z=z,
        ra=ra,
        dec=dec,
    )
    for key in ["SCI", "DQ", "ERR", "REGIONS"]:
        arr[key] = plane(key)[y, x]
    stem = f"{target}-{j}-{det}"
    np.savez_compressed(stem + ".npz", **arr)
    save(stem + ".csv", records)
    print(n, "finished", flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, [("J0454", j, i) for i in (1, 2) for j in range(1, 5)]))
