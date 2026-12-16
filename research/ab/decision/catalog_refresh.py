"""Repeat targeted archive searches and keep a compact record of the returned objects."""

from acquire import *
import io
import xml.etree.ElementTree as ET
from datetime import datetime, timezone


def repeat(t):
    row = dict(
        service=t["service"], url=t["url"], utc=datetime.now(timezone.utc).isoformat()
    )
    try:
        r = requests.get(t["url"], timeout=24)
        r.raise_for_status()
        if t["service"] == "SIM":
            rec = [list(i) for i in csv.reader(io.StringIO(r.text))]
            assert rec[0][0] == "main_id"
            lines = rec[1:]
        else:
            xml = ET.fromstring(r.content)
            lines = [[v.text or "" for v in entry] for entry in xml.iter("TR")]
        assert lines
        return dict(
            **row, count=len(lines), sha=hashlib.sha256(r.content).hexdigest(), error=""
        ), lines
    except Exception as e:
        return dict(**row, count="", sha="", error=str(e)[:120]), []


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        result = list(
            pool.map(
                repeat,
                [
                    t
                    for t in read("../catalog/requests.csv")
                    if t["field"] == "SW" and t["service"] in ["SIM", "NED"]
                ],
            )
        )
    save("catalog_queries.csv", [t[0] for t in result])
    hits = []
    for i, lines in result:
        print(i["service"], i["count"], i["error"], lines[:1])
        for t in lines:
            if i["service"] == "SIM":
                name, ra, dec, kind, z = t[:5]
            else:
                name, ra, dec, kind, _, z = t[1:7]
            hits.append(
                dict(service=i["service"], name=name, ra=ra, dec=dec, kind=kind, z=z)
            )
    if hits:
        save("catalog_hits.csv", hits)
