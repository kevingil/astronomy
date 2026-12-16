"""Save coverage and failures for follow-up bibliographic searches."""

from acquire import *


def query(pair):
    service, terms = pair
    try:
        if service == "openalex":
            r = requests.get(
                "https://api.openalex.org/works",
                params={
                    "filter": "fulltext.search:" + terms,
                    "per_page": 50,
                    "select": "id,title,doi",
                },
                timeout=18,
            )
            r.raise_for_status()
            js = r.json()
            rows = js["results"]
            ct = js["meta"]["count"]
            titles = [(i["title"], i["doi"] or i["id"]) for i in rows]
        if service == "inspire":
            r = requests.get(
                "https://inspirehep.net/api/literature",
                params=dict(q=terms, size=60, fields="titles,arxiv_eprints,dois"),
                timeout=18,
            )
            r.raise_for_status()
            js = r.json()["hits"]
            ct = js["total"]
            titles = [
                (
                    i["metadata"]["titles"][0]["title"],
                    "https://inspirehep.net/literature/" + str(i["id"]),
                )
                for i in js["hits"]
            ]
        return [
            dict(service=service, terms=terms, hits=ct, title=a, reference=b)
            for a, b in titles or [("", "")]
        ]
    except Exception as e:
        return [
            dict(
                service=service,
                terms=terms,
                hits="unavailable",
                title=str(e)[:90],
                reference="",
            )
        ]


if __name__ == "__main__":
    jobs = [
        ("openalex", q)
        for q in [
            '"J0411-4819" AND "0.922"',
            '"J0411-4819" AND "MUSE"',
            '"116.28YT"',
            '"DESJ0411-4819" AND "spiral"',
        ]
    ]
    jobs += [
        ("inspire", q)
        for q in [
            'fulltext "J0411-4819" and (fulltext "0.9219" or fulltext "0.9218" or fulltext "0.92194")',
            'fulltext "J0411-4819" and (fulltext "source planes" or fulltext "counterimage")',
            'fulltext "116.28YT.001"',
            'fulltext "J041110.98-481939.3"',
            'fulltext "J0411-4819" and fulltext "spiral"',
        ]
    ]
    with ThreadPoolExecutor(3) as pool:
        save("literature.csv", [x for row in pool.map(query, jobs) for x in row])
