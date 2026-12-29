"""Read SkyDex main without modifying the checkout."""

import math
import os
import re
import subprocess as sp
import tarfile

from fetch import save

rev = "389fbcc510e5f5c47270d4fda9621d9b2a5331f6"
proc = sp.Popen(
    ["git", "-C", os.environ["U"], "archive", rev, "findings/*.md"], stdout=sp.PIPE
)
positions = []
mentions = []
count = 0
with tarfile.open(fileobj=proc.stdout, mode="r|") as arc:
    for entry in arc:
        if (
            not entry.isfile()
            or entry.name.count("/") != 1
            or entry.name.endswith("/_template.md")
        ):
            continue
        s = arc.extractfile(entry).read().decode(errors="replace")
        count += 1
        if re.search(r"J0224.{0,4}4711|J022426|jw04691|2612\.28618", s, re.I):
            mentions.append(entry.name)
        field = re.search(r"^coords:\s*(.{0,320})", s, re.M | re.S)
        if not field:
            continue
        vals = [
            re.search(
                key
                + r"""['"]?\s*:\s*['"]?([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)""",
                field[1],
            )
            for key in ["ra_deg", "dec_deg"]
        ]
        if not all(vals):
            continue
        a, b = [float(m[1]) for m in vals]
        sep = (
            math.degrees(
                math.acos(
                    min(
                        1,
                        math.sin(math.radians(b)) * math.sin(math.radians(-47.19147))
                        + math.cos(math.radians(b))
                        * math.cos(math.radians(-47.19147))
                        * math.cos(math.radians(a - 36.10992)),
                    )
                )
            )
            * 3600
        )
        positions.append((sep, entry.name))
assert proc.wait() == 0
save(
    "sky.csv",
    [
        dict(
            revision=rev,
            files=count,
            parsed=len(positions),
            within60=sum(r[0] < 60 for r in positions),
            nearest=min(positions)[1],
            arcsec=min(positions)[0],
            mentions=" ".join(mentions),
        )
    ],
)
