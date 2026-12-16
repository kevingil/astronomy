"""Prepare URLs for the inner doublet follow-up. Run from submission code directory."""

from archive import *
import os

windows = dict(
    O2=(7085, 7240), Ne=(7360, 7510), Hd=(7810, 7955), Hg=(8270, 8415), Hb=(9265, 9352)
)
rows = []
for t in read(os.path.join(os.environ["M"], "core-inputs.csv")):
    if t["start"] != "7050":
        continue
    for k, (lo, hi) in windows.items():
        url = t["url"].split("&BAND=")[0] + f"&BAND={lo}e-10+{hi}e-10"
        rows.append(
            dict(
                key=t["j"] + "-" + k,
                obs=t["obs"],
                date=t["date"],
                url=url,
                raw=t["raw"],
            )
        )
write("inputs.csv", fetch(Path(os.environ["S"]) / "ab/inner", rows))
