"""HEASARC cone searches with non-empty same-table controls."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import json
import pyvo
from astropy.coordinates import SkyCoord

center = (350.33897288, 11.90414128)
url = "https://heasarc.gsfc.nasa.gov/xamin/vo/tap"
names = """csc cscstack bmwchancat cxoxassist xmmxassist xmmssc xmmslewcln swiftlsxps swift2sxps swif1swxrt rass2rxs wgacat bmwhricat milliquas qorgcat aavsovsx veroncat lqac romabzcat xmmomcat""".split()


def check(table):
    rec = dict(table=table, utc=datetime.now(timezone.utc).isoformat(), service=url)
    try:
        service = pyvo.dal.TAPService(url)

        def query(q):
            r = service.run_sync(q, maxrec=10000)
            if r.status[0] != "OK" or len(r) >= 10000:
                raise ValueError(str(r.status))
            return r.to_table()

        def cone(x, y, r):
            return f"SELECT ra, dec FROM {table} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{x:.10f},{y:.10f},{r:.8f}))"

        rec["query"] = cone(*center, 0.1)
        t = query(rec["query"])
        rec["rows"] = len(t)
        if len(t):
            d = (
                SkyCoord(t["ra"], t["dec"], unit="deg")
                .separation(SkyCoord(*center, unit="deg"))
                .arcsec
            )
            rec["nearest_arcsec"] = float(d.min())
            rec["closest"] = [float(t[k][d.argmin()]) for k in ("ra", "dec")]
        ref = query(
            f"SELECT TOP 1 ra, dec FROM {table} WHERE ra IS NOT NULL AND dec IS NOT NULL"
        )[0]
        rec["control"] = cone(ref["ra"], ref["dec"], 0.001)
        c = query(rec["control"])
        rec["control_rows"] = len(c)
        assert any(
            SkyCoord(c["ra"], c["dec"], unit="deg")
            .separation(SkyCoord(ref["ra"], ref["dec"], unit="deg"))
            .arcsec
            < 0.01
        )
        rec["validated"] = True
    except Exception as e:
        rec["error"] = str(e)[:180]
    print(
        table,
        rec.get("rows"),
        rec.get("nearest_arcsec"),
        rec.get("control_rows"),
        rec.get("error", ""),
        flush=True,
    )
    return rec


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        Path("cones.json").write_text(
            json.dumps(list(pool.map(check, names)), indent=2) + "\n"
        )
