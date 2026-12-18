import bz2
import io

from astropy.io import fits

from fetch import cache, jobs, json, save

items = []
for r in json.load(open(cache / "gem.json")):
    name = r["filename"]
    items.append((name, "https://archive.gemini.edu/file/" + name.removesuffix(".bz2")))
jobs("gemini.csv", items)
out = []
for name, _ in items:
    if not (cache / name).exists():
        continue
    raw = (cache / name).read_bytes()
    h = fits.open(io.BytesIO(bz2.decompress(raw) if raw[:2] == b"BZ" else raw))[
        0
    ].header
    out.append(
        dict(
            file=name,
            **{
                k: h.get(k)
                for k in [
                    "PA",
                    "INSTRUME",
                    "MASKNAME",
                    "FPMASK",
                    "GRATING",
                    "XOFFSET",
                    "YOFFSET",
                    "RA",
                    "DEC",
                    "PIXSCALE",
                    "CRPA",
                    "IAA",
                ]
            },
        )
    )
if out:
    save("slits.csv", out)
