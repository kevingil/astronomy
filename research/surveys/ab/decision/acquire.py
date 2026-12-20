"""Get small new SODA spectra for the outer arc and the deflector."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "inversion"))
from data import *
import requests
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import parse_qs, urlparse

out = ROOT / "xrayhunt_runs/ab/decision"
out.mkdir(exist_ok=True, parents=True)
obs = read(base / "inputs.csv")


def obtain(item):
    j, band = item
    name = f"{j}-{band}"
    orig = next(t for t in obs if t["key"] == f"{j}-O2")
    url = orig["url"].split("?")[0]
    pars = dict(
        ID=parse_qs(urlparse(orig["url"]).query)["ID"][0],
        CIRCLE=f"{bcg[0]} {bcg[1]} " + ("0.0034" if band == "C" else "0.0016"),
        BAND={"C": "5.1600e-07 5.4000e-07", "Ca": "5.4400e-07 6.4000e-07"}[band],
    )
    loc = out / (name + ".fits")
    uri = requests.Request("GET", url, params=pars).prepare().url
    if not loc.exists():
        res = requests.get(uri, timeout=65)
        res.raise_for_status()
        assert res.content[:6] == b"SIMPLE", res.content[:60]
        loc.write_bytes(res.content)
    with fits.open(loc) as hd:
        h = hd[0].header
        assert " ".join(h[k] for k in h if k.startswith("PROV")) == orig["raw"]
        f = hd["DATA"]
        assert f.header["CTYPE3"] == "AWAV"
        print(name, f.data.shape, flush=True)
        return dict(
            key=name,
            obs=orig["obs"],
            url=uri,
            sha=hashlib.sha256(f.data.tobytes()).hexdigest(),
        )


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        rows = list(pool.map(obtain, [(j, b) for j in range(4) for b in ["C", "Ca"]]))
    if Path("spectra.csv").exists():
        assert rows == read("spectra.csv")
    else:
        save("spectra.csv", rows)
    dst = out / "emiles.npz"
    if not dst.exists():
        response = requests.get(
            "https://raw.githubusercontent.com/micappe/ppxf_data/main/spectra_emiles_9.0.npz",
            timeout=60,
        )
        response.raise_for_status()
        dst.write_bytes(response.content)
    assert (
        hashlib.sha256(dst.read_bytes()).hexdigest()
        == "6a1b1a70db4d95f67afe0adbe254f111eb2b50412b9f311714c54ffba18c6f0e"
    )
