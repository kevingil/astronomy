"""Isolated [OI] night sky proxy for differential spectral resolution."""

from retrieve import cache
import csv, requests, hashlib, os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from astropy.io import fits

root = (
    Path(__file__).resolve().parents[2]
    / "spt0411-inner/skydex/findings/code/muse-spt0411-inner"
)


def fetch(r):
    name = r["key"][0] + "-sky.fits"
    u = r["url"].split("&BAND")[0] + "&BAND=6284e-10+6317e-10"
    p = cache / name
    if not p.exists():
        b = requests.get(u, timeout=65)
        b.raise_for_status()
        if b.content.startswith(b"SIMPLE"):
            p.write_bytes(b.content)
        else:
            raise ValueError(b.text[:125])
    with fits.open(p) as f:
        return [
            name,
            u,
            hashlib.sha256(f["STAT"].data.tobytes()).hexdigest(),
            f[0].header["SPEC_RES"],
        ]


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool, open("sky.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "url", "stat_sha", "spec_res"])
        w.writerows(
            pool.map(
                fetch,
                [
                    r
                    for r in csv.DictReader(open(root / "inputs.csv"))
                    if r["key"].endswith("-O2")
                ],
            )
        )
