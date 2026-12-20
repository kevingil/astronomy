from pathlib import Path
import io, csv, gzip, hashlib, requests, tarfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from astropy.io import fits

base = Path(__file__).resolve().parent
cache = base.parents[2] / "xrayhunt_runs/ab/webb"
cache.mkdir(parents=True, exist_ok=True)


def read(name):
    with open(base / (name + ".csv")) as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with open(base / (name + ".csv"), "w") as f:
        w = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


fields = {
    t["target_name"]: (float(t["s_ra"]), float(t["s_dec"]))
    for t in read("../../next/alma")
}


def xy(a, b, x, y):
    return (np.asarray(a, float) - x) * 3600 * np.cos(np.deg2rad(y)), (
        np.asarray(b, float) - y
    ) * 3600


def sep(a, b, x, y):
    return np.hypot(*xy(a, b, x, y))


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url, p):
    if not p.exists():
        with requests.get(url, stream=True, timeout=80) as r:
            r.raise_for_status()
            with p.with_suffix(".part").open("wb") as f:
                for data in r.iter_content(1024 * 1024):
                    f.write(data)
            p.with_suffix(".part").replace(p)
    return sha(p)
