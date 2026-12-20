import hashlib
from concurrent.futures import ThreadPoolExecutor

from astropy.io import fits

from discover import cache, read, requests, save


def fetch(t):
    name = t["name"]
    dst = cache / (name + "-mfs.fits")
    row = dict(name=name, url=t["url"], sha="", bytes="", error="")
    try:
        if not dst.exists():
            r = requests.get(t["url"], timeout=100)
            r.raise_for_status()
            assert (
                r.content.startswith(b"SIMPLE")
                or (t["url"].endswith(".gz") and r.content[:2] == bytes([31, 139]))
            ) and len(r.content) == int(t["bytes"])
            dst.write_bytes(r.content)
        row.update(
            sha=hashlib.sha256(dst.read_bytes()).hexdigest(), bytes=dst.stat().st_size
        )
        h = fits.getheader(dst)
        print(name, h["CRVAL3"], h.get("BMAJ", 0) * 3600, h["NAXIS1"], flush=True)
    except Exception as e:
        row["error"] = repr(e)[:180]
        print(name, row["error"], flush=True)
    return row


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        save(
            "mfs",
            list(
                pool.map(
                    fetch, [t for t in read("links") if ".mfs.I.pbcor.fits" in t["url"]]
                )
            ),
        )
