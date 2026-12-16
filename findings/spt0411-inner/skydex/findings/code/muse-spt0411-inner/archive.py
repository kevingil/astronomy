"""Fetch ESO MUSE slices, checking provenance, flux array and coordinate grid."""

import csv, hashlib, io, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import requests

BASE = Path(__file__).resolve().parent


def read(name):
    with (BASE / name).open() as f:
        return list(csv.DictReader(f))


def write(name, rows):
    with Path(name).open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def job(args):
    folder, row = args
    dst = folder / (row["key"] + ".fits")
    if dst.exists():
        body = dst.read_bytes()
    else:
        for attempt in range(3):
            try:
                r = requests.get(row["url"], timeout=90)
                r.raise_for_status()
                body = r.content
                assert body.startswith(b"SIMPLE")
                break
            except Exception:
                if attempt == 2:
                    raise
    with fits.open(io.BytesIO(body)) as hd:
        data = hd["DATA"].data
        h = hd[0].header
        assert " ".join(h[k] for k in h if k.startswith("PROV")) == row["raw"]
        w = WCS(hd["DATA"].header)
        assert w.wcs.ctype[2] == "AWAV" and data.shape[1:] == (206, 206)
        sig = hashlib.sha256(data.tobytes()).hexdigest()
        if row.get("science_sha"):
            assert row["science_sha"] == sig
        wave = w.spectral.pixel_to_world_values(np.arange(len(data))) * 1e10
        assert np.allclose(np.diff(wave), 1.25)
        if row.get("start"):
            assert abs(float(row["start"]) - wave[0]) < 0.0001 and len(data) == int(
                row["planes"]
            )
        row.update(start=round(wave[0], 6), planes=len(data), science_sha=sig)
    if not dst.exists():
        dst.write_bytes(body)
    print(row["key"], row["start"], row["planes"], flush=True)
    return row


def fetch(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as pool:
        return list(pool.map(job, [(folder, t) for t in rows]))


if __name__ == "__main__":
    fetch(Path(sys.argv[1]), read("inputs.csv"))
