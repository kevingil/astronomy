from fetch import *
from urllib.parse import urlencode
import datetime

a, b = 63.5506, -46.2075


def jobs():
    hosts = dict(
        c="https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync",
        e="https://eas.esac.esa.int/tap-server/tap/sync",
        g="https://gea.esac.esa.int/tap-server/tap/sync",
    )
    for k, n, query in [
        (
            "c",
            "CADC",
            f"SELECT TOP 300 o.collection,o.observationID,o.proposal_id,o.instrument_name,o.target_name,p.dataProductType FROM caom2.Plane p JOIN caom2.Observation o ON p.obsID=o.obsID WHERE o.collection IN ('HST','JWST','GEMINI','CFHT') AND 1=CONTAINS(POINT('ICRS',{a},{b}),p.position_bounds)",
        ),
        (
            "e",
            "EuclidQ1",
            f"SELECT object_id,right_ascension AS ra,declination AS dec FROM q1.mer_catalogue WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),CIRCLE('ICRS',{a},{b},0.005))",
        ),
        (
            "g",
            "Gaia",
            f"SELECT source_id,ra,dec,parallax,pmra,pmdec,phot_g_mean_mag FROM gaiadr3.gaia_source WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.005))",
        ),
    ]:
        yield (
            n,
            hosts[k]
            + "?"
            + urlencode(
                dict(
                    REQUEST="doQuery",
                    LANG="ADQL",
                    QUERY=query,
                    FORMAT="csv",
                    MAXREC=1000,
                )
            ),
        )
    for k, t in [
        ("VISTA", "II/367/vhs_dr5,II/376/vikingdr5,II/328/allwise,II/246/out"),
        ("SPEC", "VII/250, VII/259, VII/283, VII/291"),
        ("LENS", "J/ApJS/227/3,J/ApJS/232/15,J/ApJS/243/17,J/MNRAS/484/5330"),
    ]:
        yield (
            k,
            "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?"
            + urlencode(
                {
                    "-source": t.replace(" ", ""),
                    "-c": f"{a} {b}",
                    "-c.rs": 20,
                    "-out.max": 99,
                    "-out.add": "_r,_RAJ,_DEJ",
                    "-sort": "_r",
                }
            ),
        )


def run(job):
    k, u = job
    row = dict(name=k, url=u, status="", sha256="", error="")
    try:
        r = requests.get(u, timeout=35)
        row.update(status=r.status_code, sha256=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        (cache / ("ACT-" + k)).write_bytes(r.content)
        print(k, len(r.content), r.content[:40], flush=True)
    except Exception as e:
        row["error"] = str(e)[:150]
        print(k, row["error"], flush=True)
    return row


def query(s):
    u = "https://inspirehep.net/api/literature?" + urlencode(
        dict(q=s, size=100, fields="titles,arxiv_eprints,dois")
    )
    try:
        r = requests.get(u, timeout=25)
        r.raise_for_status()
        o = r.json()["hits"]
        print(s, o["total"], flush=True)
        return [
            dict(
                url=u,
                n=o["total"],
                key=t["id"],
                title=t["metadata"]["titles"][0]["title"],
            )
            for t in o["hits"]
        ] or [dict(url=u, n=o["total"], key="", title="")]
    except Exception as e:
        print(s, str(e)[:120])
        return [dict(url=u, n="", key="", title=str(e)[:120])]


if __name__ == "__main__":
    cache.mkdir(parents=True, exist_ok=True)
    phrases = [
        'fulltext "J0414.2-4612"',
        'fulltext "Abell 3236" and fulltext "lens"',
        'fulltext "A3236" and fulltext "lens"',
        'fulltext "J0414-4612" and fulltext "lens"',
        'fulltext "J041411" and fulltext "4612"',
        'fulltext "Abell 3236" and fulltext "MUSE"',
        'fulltext "A3236" and fulltext "MUSE"',
        'fulltext "Abell 3236" and fulltext "0.711"',
        'fulltext "J0414.2-4612" and fulltext "0.711"',
    ]
    with ThreadPoolExecutor(4) as p:
        save("act-priors", [x for batch in p.map(query, phrases) for x in batch])
        save("act-archives", list(p.map(run, jobs())))
