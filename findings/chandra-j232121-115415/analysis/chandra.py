"""Build CIAO observation trees from the CXC archive, check against recorded hashes."""

import gzip
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from astropy.io import fits

here = Path(__file__).parent


def load(n):
    root = f"https://cxc.cfa.harvard.edu/cdaftp/byobsid/{n[-1]}/{n}/"
    for sub in ("", "primary/", "secondary/"):
        folder = Path(n) / sub
        folder.mkdir(exist_ok=True, parents=True)
        r = requests.get(root + sub, timeout=90)
        r.raise_for_status()
        names = re.findall(r'href="([a-zA-Z0-9_.-]+\.fits(?:\.gz)?)"', r.text)
        assert names
        for name in sorted(names):
            if "img2" in name or "eph1" in name:
                continue
            p = folder / name.removesuffix(".gz")
            url = root + sub + name
            if not p.exists():
                resp = requests.get(url, timeout=240)
                resp.raise_for_status()
                raw = resp.content
                p.write_bytes(
                    gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw
                )
            with fits.open(p) as f:
                for h in f:
                    if "CHECKSUM" in h.header:
                        assert h.verify_checksum() == 1, p
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            if known:
                assert known.get(url) == digest, url
            print(digest, url, flush=True)


log = here / "chandra.txt"
known = (
    {u: d for d, u in [line.split() for line in log.read_text().splitlines()]}
    if log.exists()
    else {}
)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(load, "30584 30474 28070 28071 28066 28067 28068 28069".split()))
