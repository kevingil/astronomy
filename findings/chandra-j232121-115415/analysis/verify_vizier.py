"""VizieR checks with a positive control per table. A missing response is unresolved."""

from datetime import datetime, timezone
from pathlib import Path
import json
import requests

service = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
target = "350.33897288 +11.90414128"
tests = [
    (
        "V/164/dr5",
        "LAMOST J232128.94+120005",
        "350.3706 +12.0015",
        "J232128.94+120005",
        15,
    ),
    ("VII/294/catalog", "3C 273", "187.277915 +2.05239", "3C 273", 15),
    ("IX/57/csc2master", "3C 273", "187.277915 +2.05239", "J122906.6+020308", 15),
    ("B/vsx/vsx", "RR Lyr", "291.36631 +42.78436", "RR Lyr", 20),
]


def cone(table, center, radius):
    p = {
        "-source": table,
        "-c": center,
        "-c.rs": radius,
        "-out.max": 100,
        "-out.add": "_r",
    }
    r = requests.get(service, params=p, timeout=55)
    r.raise_for_status()
    if (
        "#Name: " + table + "\n" not in r.text
        or "#INFO\tError=" in r.text
        or "#Table\t" not in r.text
        or "#Column\t_r\t" not in r.text
    ):
        raise ValueError("unexpected response for " + table)
    records = []
    for line in r.text.splitlines():
        if not line or line.startswith("#"):
            continue
        try:
            sep = float(line.split("\t")[0])
        except ValueError:
            continue
        if not 0 <= sep <= radius + 0.01:
            raise ValueError("Out of bounds")
        records.append((sep, line))
    if len(records) >= 100:
        raise ValueError("Possible truncation")
    return r.url, records


if __name__ == "__main__":
    summaries = []
    for table, name, c, expected, r in tests:
        data = dict(
            utc=datetime.now(timezone.utc).isoformat(),
            table=table,
            control=name,
            radius_arcsec=r,
        )
        try:
            data["control_url"], control = cone(table, c, r)
            matches = [d for d, line in control if expected in line]
            if not matches or min(matches) > 1:
                raise ValueError("Control failed")
            data["control_offset"] = min(matches)
            data["target_url"], found = cone(table, target, r)
            data["offsets_arcsec"] = [d for d, _ in found]
        except Exception as exc:
            data["unresolved"] = str(exc)
        summaries.append(data)
        print(table, data.get("unresolved", data.get("offsets_arcsec")), flush=True)
    Path("vizier.json").write_text(json.dumps(summaries, indent=2) + "\n")
