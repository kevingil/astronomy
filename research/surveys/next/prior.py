"""Survey title and abstract checks. These queries cannot determine priority."""

import hashlib
import xml.etree.ElementTree as ET

from inventory import ThreadPoolExecutor, requests, write

fields = {
    "SPT": ["SPT-CLJ0411-4819", "SPT-CL J0411-4819", "SPT0411-4819"],
    "ACT": ["ACT-CL J0414.2-4612", "ACT-CLJ0414.2-4612", "J0414-4612"],
    "ALMA": ["UDS16442", "UDS28473", "2024.1.00100.L"],
    "FCC": ["FCC120", "FCC 120"],
}


def get(arg):
    name, terms, service = arg
    q = " OR ".join(
        ("all:" if service == "arXiv" else "fulltext ") + f'"{i}"' for i in terms
    )
    if service == "arXiv":
        url = "https://export.arxiv.org/api/query"
        params = {"search_query": q, "max_results": 40}
    else:
        url = "https://inspirehep.net/api/literature"
        params = {"q": q, "fields": "titles,arxiv_eprints", "size": 80}
    row = {
        "field": name,
        "service": service,
        "url": requests.Request("GET", url, params=params).prepare().url,
        "sha": "",
        "total": "",
        "error": "",
    }
    refs = []
    try:
        r = requests.get(url, params=params, timeout=32)
        r.raise_for_status()
        row["sha"] = hashlib.sha256(r.content).hexdigest()
        if service == "arXiv":
            root = ET.fromstring(r.content)
            row["total"] = root.findtext("{*}totalResults")
            for t in root.findall("{*}entry"):
                refs.append((t.findtext("{*}id"), t.findtext("{*}title")))
        else:
            hits = r.json()["hits"]
            row["total"] = hits["total"]
            for t in hits["hits"]:
                refs.append(
                    (
                        "https://inspirehep.net/literature/" + t["id"],
                        t["metadata"]["titles"][0]["title"],
                    )
                )
    except (
        requests.RequestException,
        ValueError,
        KeyError,
        IndexError,
        ET.ParseError,
    ) as e:
        row["error"] = str(e)[:136]
    return row, [
        {"field": name, "service": service, "url": k, "title": " ".join(v.split())}
        for k, v in refs
    ]


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        results = list(
            pool.map(
                get,
                [(k, t, s) for s in ["INSPIRE", "arXiv"] for k, t in fields.items()],
            )
        )
    write("searches", [r[0] for r in results])
    if any(r[1] for r in results):
        write("papers", [p for r in results for p in r[1]])
