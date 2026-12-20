"""Small additional independent wavelength windows from the same ACT exposures."""

from retrieve import cache, hashlib, requests, ThreadPoolExecutor, csv, cat
from astropy.io import fits

act = cat.parents[1] / "act0414-200/skydex/findings/code/muse-act0414-200"


def fetch(r):
    name = r["key"][0] + "-break.fits"
    u = (
        r["url"].split("&CIRCLE")[0]
        + "&CIRCLE=63.547706+-46.20719+0.0036&BAND=6470e-10+7090e-10"
    )
    p = cache / name
    if not p.exists():
        b = requests.get(u, timeout=110)
        b.raise_for_status()
        if b.content.startswith(b"SIMPLE"):
            p.write_bytes(b.content)
        else:
            raise ValueError(b.text[:120])
    with fits.open(p) as f:
        return [name, u, hashlib.sha256(f["DATA"].data.tobytes()).hexdigest()]


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool, open("continuum.csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["file", "url", "sha"])
        w.writerows(
            pool.map(
                fetch,
                [
                    r
                    for r in csv.DictReader(open(act / "inputs.csv"))
                    if r["key"].endswith("-O3")
                ],
            )
        )
