import concurrent.futures
import csv
import hashlib
import json
import os
from pathlib import Path

import requests

here = Path(__file__).resolve().parent
p = here.parents[1] / "repeat-ifu"
cache = Path(os.getenv("WEST_CACHE", here.parents[2] / "xrayhunt_runs/west-deep"))
cache.mkdir(exist_ok=True, parents=True)


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def save(path, rs):
    with open(path, "w") as f:
        w = csv.DictWriter(f, rs[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rs)


def get(item):
    name, url = item
    path = cache / name
    rec = dict(name=name, status="", bytes=0, sha256="", url=url)
    try:
        if not path.exists():
            r = requests.get(url, timeout=120)
            rec["status"] = r.status_code
            r.raise_for_status()
            path.write_bytes(r.content)
        rec.update(
            status=200,
            bytes=path.stat().st_size,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
    except Exception as e:
        print(name, str(e)[:90], flush=True)
    print(name, rec["status"], rec["bytes"], flush=True)
    return rec


def jobs(name, items, n=4):
    with concurrent.futures.ThreadPoolExecutor(n) as ex:
        save(name, list(ex.map(get, items)))


def url(site, **params):
    return requests.Request("GET", site, params=params).prepare().url


def mast(service, params):
    return url(
        "https://mast.stsci.edu/api/v0/invoke",
        request=json.dumps(
            dict(service=service, params=params, format="json", pagesize=5000, page=1)
        ),
    )


if __name__ == "__main__":
    items = [
        (t + ".fits", next(r["url"] for r in read(p / (t + ".csv")) if r["idx"] == "4"))
        for t in ("early", "late")
    ]
    for i, q in enumerate(
        [
            'fulltext "J0224-4711"',
            'fulltext "J0224" and (title quasar or title quasars)',
            "a Prieto-Jimenez",
            'fulltext "04691" and fulltext "JWST"',
            'fulltext "J0224" and fulltext "companion"',
            'fulltext "J0224" and fulltext "ASPIRE"',
        ]
    ):
        items.append(
            (
                f"inspire{i}.json",
                url(
                    "https://inspirehep.net/api/literature",
                    q=q,
                    size=200,
                    fields="titles,arxiv_eprints,dois,earliest_date,abstracts",
                ),
            )
        )
    items += [
        (
            "mast.json",
            mast(
                "Mast.Caom.Filtered.Position",
                dict(
                    columns="obsid,obs_collection,proposal_id,instrument_name,dataproduct_type,target_name,obs_id,filters,dataRights,t_min,t_max,s_ra,s_dec",
                    position="36.10992, -47.19147, 0.002",
                    filters=[
                        dict(
                            paramName="obs_collection", values=["HST", "JWST", "ROMAN"]
                        )
                    ],
                ),
            ),
        ),
        (
            "datacite.json",
            url(
                "https://api.datacite.org/dois",
                query="J0224-4711",
                **{"page[size]": 100},
            ),
        ),
        (
            "aspire.json",
            "https://api.figshare.com/v2/articles?doi=10.25405/ncl.34550424",
        ),
        (
            "openalex.json",
            url(
                "https://api.openalex.org/works",
                search='"J0224-4711"',
                sort="publication_date:desc",
                per_page=100,
            ),
        ),
    ]
    jobs("downloads.csv", items)
