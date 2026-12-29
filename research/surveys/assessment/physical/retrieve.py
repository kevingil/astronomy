from pathlib import Path
import sys, csv, hashlib, requests
from concurrent.futures import ThreadPoolExecutor

cat = Path(__file__).resolve().parents[2] / "ab/catalog"
sys.path.insert(0, str(cat))
import act_vis

cache = act_vis.cache
cache.mkdir(exist_ok=True, parents=True)


def get(r):
    p = cache / r["name"]
    if not p.exists():
        resp = requests.get(r["url"], timeout=70)
        resp.raise_for_status()
        p.write_bytes(resp.content)
    print(p.name, hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], flush=True)


def section(row):
    try:
        return act_vis.cut(row)
    except Exception as e:
        print(row, e, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        inputs = list(csv.DictReader(open(cat / "act-inputs.csv")))
        jobs = [pool.submit(get, r) for r in inputs]
        tiles = [
            (r["key"], r["url"]) for r in csv.DictReader(open(cat / "act-tiles.csv"))
        ]
        jobs[0].result()
        for r in csv.DictReader(open(cache / "ACT-SIA.csv")):
            u = r["access_url"]
            if "BGSUB-MOSAIC" in u:
                print(u.split("/")[-1][:60], flush=True)
            for b in ("Y", "J"):
                if "BGSUB-MOSAIC-NIR-" + b + "_" in u:
                    tiles.append(("ACT-" + b, u))
        rows = list(filter(None, pool.map(section, tiles)))
        act_vis.save("image_receipts", rows)
        for j in jobs:
            j.result()
