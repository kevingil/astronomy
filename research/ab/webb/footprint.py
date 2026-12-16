from common import *
import re


def fetch(field):
    a, b = fields[field]
    query = f"""SELECT DISTINCT o.proposal_id,o.instrument_name,p.productID,p.energy_bandpassName,p.dataRelease,p.position_bounds,p.energy_bounds_lower,p.energy_bounds_upper,p.time_exposure FROM caom2.Plane p JOIN caom2.Observation o ON p.obsID=o.obsID WHERE o.collection='JWST' AND p.productID LIKE '%-PRODUCT' AND p.dataRelease<'2026-12-17' AND 1=INTERSECTS(p.position_bounds,CIRCLE('ICRS',{a},{b},0.010))"""
    req = requests.get(
        "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync",
        params=dict(
            REQUEST="doQuery", LANG="ADQL", QUERY=query, FORMAT="csv", MAXREC=20000
        ),
        timeout=70,
    )
    print(field, req.status_code, req.text[:320], flush=True)
    req.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(req.text)))
    save("coverage-" + field, rows)
    return dict(
        field=field,
        url=req.url,
        sha256=hashlib.sha256(req.content).hexdigest(),
        rows=len(rows),
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        save("coverage", list(pool.map(fetch, fields)))
