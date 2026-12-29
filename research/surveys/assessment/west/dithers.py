import hashlib

import numpy as np

from single import files
from spectra import cache, center, load, measure, read, save

manifest = {row["name"]: row for row in read("exposures.csv")}
rows = []
for name, url in sorted(files()):
    path = cache / name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest[name]["sha256"]
    data = load(path)
    nrs1 = "nrs1" in name
    xy = center(*data[:2], 5008.24 if nrs1 else 6564.61)
    for dx in [1.705, 1.305]:
        for line in ["O3", "O3w", "Hb"] if nrs1 else ["Ha"]:
            m = measure(data, xy, line, 0.2 if dx == 1.705 else 0.15, dx=dx)
            rows.append(
                dict(
                    file=name,
                    west=dx,
                    line=line,
                    coverage=m[0]["coverage"] if m else "",
                    flux=m[0]["flux"] if m else "",
                    score=m[0]["score"] if m else "",
                )
            )
save("dithers.csv", rows)
for dx in (1.705, 1.305):
    for k in ("jw04691", "jw04528"):
        for l in ["O3", "O3w", "Hb", "Ha"]:
            vals = [
                r["score"]
                for r in rows
                if r["west"] == dx
                and r["file"].startswith(k)
                and r["line"] == l
                and r["score"] != ""
            ]
            print(
                dx,
                k,
                l,
                len(vals),
                sum(x > 0 for x in vals),
                sum(x > 3 for x in vals),
                round(np.median(vals), 2),
            )
