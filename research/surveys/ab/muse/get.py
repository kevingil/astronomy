from pathlib import Path
import csv, sys, hashlib, os, time, requests, io
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

base = Path(__file__).resolve().parent
cache = Path(os.environ.get("MUSE_CACHE", base.parents[2] / "xrayhunt_runs/ab/muse"))


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def save(path, rows):
    if not rows:
        return
    with open(path, "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


obs = read(base / "../../next/muse.csv")
fields = {
    "ne": (62.814926, -48.315190, [4468235, 4468238, 4468241, 4468244]),
    "core": (62.798511, -48.327225, [4468252, 4468255, 4468258, 4468249]),
    "act": (63.547849, -46.208236, [4468196, 4468203, 4468206, 4468209]),
}
bands = [4800, 5550, 6300, 7050, 7800, 8550]


def inventory(field):
    a, b, numbers = fields[field]
    return [t for n in numbers for t in obs if int(t["obs_id"]) == n]


def item(args):
    field, j, start = args
    t = inventory(field)[j]
    a, b, _ = fields[field]
    params = dict(
        ID=t["access_url"].split("ID=")[-1],
        CIRCLE=f"{a} {b} 0.0057",
        BAND=f"{(start - 25) * 1e-10:.7e} {(start + 775) * 1e-10:.7e}",
    )
    url = (
        requests.Request(
            "GET", "https://dataportal.eso.org/dataPortal/soda/sync", params=params
        )
        .prepare()
        .url
    )
    stem = f"{field}-{j}-{start}"
    dst = cache / (stem + ".npz")
    rec = dict(
        field=field,
        j=j,
        obs=t["obs_id"],
        start=start,
        url=url,
        n="",
        sha256="",
        science_sha="",
        date="",
        raw="",
        error="",
    )
    if dst.exists() and dst.with_suffix(".csv").exists():
        return read(dst.with_suffix(".csv"))[0]
    try:
        st = time.time()
        r = requests.get(url, timeout=110)
        r.raise_for_status()
        if not r.content.startswith(b"SIMPLE"):
            raise ValueError(r.content[:90])
        with fits.open(io.BytesIO(r.content)) as hd:
            h = hd[0].header
            data = hd["DATA"].data
            raw = " ".join(h[k] for k in h if k.startswith("PROV"))
            assert raw and raw == t["raw"]
            w = WCS(hd["DATA"].header)
            assert w.wcs.ctype[2] == "AWAV"
            wave = w.spectral.pixel_to_world_values(np.arange(len(data))) * 1e10
            assert len(wave) >= 630
            rec.update(
                n=len(r.content),
                sha256=hashlib.sha256(r.content).hexdigest(),
                science_sha=hashlib.sha256(data.tobytes()).hexdigest(),
                raw=raw,
                date=h["DATE-OBS"],
            )
            np.savez(dst, flux=data, wave=wave, h=w.celestial.to_header().tostring())
        save(dst.with_suffix(".csv"), [rec])
        print(stem, len(r.content), data.shape, round(time.time() - st, 1), flush=True)
    except Exception as e:
        rec["error"] = str(e)[:155] or repr(e)
        print(stem, rec["error"], flush=True)
    return rec


if __name__ == "__main__":
    field = sys.argv[1]
    cache.mkdir(exist_ok=True, parents=True)
    jobs = [
        (field, j, k)
        for k in [6300, 7050, 4800, 5550, 7800, 8550]
        for j in range(len(inventory(field)))
    ]
    rows = []
    with ThreadPoolExecutor(int(os.environ.get("NWORKERS", "3"))) as pool:
        for done in as_completed([pool.submit(item, t) for t in jobs]):
            rows.append(done.result())
            save(
                field + "-inputs.csv",
                sorted(rows, key=lambda t: (int(t["j"]), int(t["start"]))),
            )
