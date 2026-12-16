"""Rebuild the field shortlist using archive metadata and small MUSE probes. Run here in a scratch copy."""

import csv
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

eso = "https://archive.eso.org/tap_obs/sync"
alma = "https://almascience.eso.org/tap/sync"
cadc = "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync"
fields = ["SPT-CLJ0411-4819", "ACT-CLJ0414.2-4612", "FCC120"]


def write(name, rows):
    with Path(name + ".csv").open("w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def tap(host, sql):
    r = requests.get(
        host,
        params={
            "REQUEST": "doQuery",
            "LANG": "ADQL",
            "QUERY": sql,
            "FORMAT": "csv",
            "MAXREC": 50000,
        },
        timeout=75,
    )
    r.raise_for_status()
    if r.text.lstrip().startswith("<"):
        raise ValueError(r.text[:450])
    return list(csv.DictReader(io.StringIO(r.text))), r.url


def probe(t):
    r = dict(t, url="", sha256="", raw="", valid_fraction="", error="")
    try:
        x = requests.get(
            "https://dataportal.eso.org/dataPortal/soda/sync",
            params={
                "ID": t["access_url"].split("ID=")[1],
                "CIRCLE": t["s_ra"] + " " + t["s_dec"] + " 0.00045",
                "BAND": "7.48e-7 7.52e-7",
            },
            timeout=50,
        )
        r["url"] = x.url
        x.raise_for_status()
        with fits.open(io.BytesIO(x.content)) as hd:
            h = hd[0].header
            r.update(
                raw=" ".join(h[k] for k in h if k.startswith("PROV")),
                valid_fraction=round(np.isfinite(hd["DATA"].data).mean(), 5),
                sha256=hashlib.sha256(x.content).hexdigest(),
            )
    except (requests.RequestException, ValueError, OSError, KeyError, IndexError) as e:
        r["error"] = str(e)[:165]
    print(t["obs_id"], r["valid_fraction"], r["raw"][:22], r["error"][:55], flush=True)
    return r


def main():
    m, q = tap(
        eso,
        "SELECT obs_id,obs_release_date,target_name,s_ra,s_dec,t_exptime,t_min,t_max,access_url,obs_collection,proposal_id,em_min,em_max FROM ivoa.ObsCore WHERE instrument_name='MUSE' AND dataproduct_type='cube' AND obs_release_date >= '2026-10-01' AND obs_release_date < '2026-12-17' AND t_exptime>=900 ORDER BY obs_release_date DESC",
    )
    subset = [t for t in m if t["target_name"] in fields and "," not in t["obs_id"]]
    with ThreadPoolExecutor(3) as pool:
        write("muse", list(pool.map(probe, subset)))
    a, u = tap(
        alma,
        "SELECT proposal_id,target_name,s_ra,s_dec,obs_release_date,t_exptime,band_list,frequency_support,member_ous_uid FROM ivoa.obscore WHERE obs_release_date<'2026-12-17' AND band_list='3' AND t_exptime>2000 AND obs_release_date>='2026-11-01' AND dataproduct_type='cube' AND science_observation='T' ORDER BY obs_release_date DESC",
    )
    distinct = {
        t["member_ous_uid"]: t for t in a if t["proposal_id"] == "2024.1.00100.L"
    }
    write("alma", list(distinct.values()))
    write(
        "queries",
        [
            {"service": "ESO", "url": q, "rows": len(m)},
            {"service": "ALMA", "url": u, "rows": len(a)},
        ],
    )
    for t in distinct.values():
        sql = f"""SELECT DISTINCT o.proposal_id,o.instrument_name,p.productID,p.energy_bandpassName,p.dataRelease FROM caom2.Plane p JOIN caom2.Observation o ON p.obsID=o.obsID WHERE o.collection='JWST' AND p.productID LIKE '%-PRODUCT' AND 1=INTERSECTS(p.position_bounds,CIRCLE('ICRS',{t["s_ra"]},{t["s_dec"]},0.00833))"""
        data, _url = tap(cadc, sql)
        print(t["target_name"], len(data))
        if data:
            write(t["target_name"], data)


if __name__ == "__main__":
    main()
