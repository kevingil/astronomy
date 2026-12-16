"""Offline diagnostic. From the astro root with xrayhunt installed, run
python results/blind_psr/check_rank.py > rank_check.csv

The ten bright, known pulsar fields are a small positive control. The separation
cut is an illustrative fixed tolerance, not a positional uncertainty model.
No new data are fetched. No repository inputs are modified.
"""

import copy
import csv
import json
import sys
from pathlib import Path

from astropy.coordinates import SkyCoord

from xrayhunt.strategies.fermi_unassoc import rank

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("blind.json")
data = json.loads(path.read_text())
if any(s["status"] != "ok" for s in data["stats"]) or any(
    d["status"] != "ok" for r in data["ranked"] for d in r["known"].values()
):
    raise ValueError("Cannot benchmark an incomplete search")
output = csv.writer(sys.stdout, lineterminator="\n")
output.writerow(
    [
        "field",
        "pulsar",
        "rows",
        "eligible_groups",
        "closest_arcsec",
        "masked_top_pick",
        "masked_top_arcsec",
        "masked_top_within_3arcsec",
        "masked_first_rank_within_3arcsec",
    ]
)
for target in data["targets"]:
    rows = [r for r in data["ranked"] if r["fermi"] == target["name"]]
    coords = {
        (float(p["ra"]), float(p["dec"]))
        for row in rows
        for p in row["known"]["psrcat"]["rows"]
        if p["name"] == target["assoc"]
    }
    if len(coords) != 1:
        raise ValueError(f"Missing or ambiguous reference position for {target}")
    pulsar = SkyCoord(*coords.pop(), unit="deg")

    def separation(row, pulsar=pulsar):
        return pulsar.separation(SkyCoord(row["ra"], row["dec"], unit="deg")).arcsec

    original = rank(rows)
    masked = copy.deepcopy(rows)
    for row in masked:
        for key in ("psrcat", "simbad"):
            check = row["known"][key]
            if check["n"] != len(check["rows"]):
                raise ValueError("Truncated control data")
            # Hide ATNF entries and pulsar-typed SIMBAD records. Leave all
            # non-pulsar neighbors and Gaia information as originally observed.
            keep = [
                x
                for x in check["rows"]
                if key == "simbad" and x["otype"].strip() not in {"Psr", "MSP"}
            ]
            check.update(n=len(keep), rows=keep)
    picks = rank(masked)
    offsets = [separation(p) for p in picks]
    output.writerow(
        [
            target["name"],
            target["assoc"],
            len(rows),
            sum(r["eligible"] for r in original),
            round(min(map(separation, rows)), 3),
            picks[0]["xname"],
            round(offsets[0], 3),
            offsets[0] <= 3,
            next((i for i, d in enumerate(offsets, 1) if d <= 3), None),
        ]
    )
