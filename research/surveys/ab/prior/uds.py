from concurrent.futures import ThreadPoolExecutor
import requests, subprocess, os, hashlib, sys

sys.path.insert(0, "../../next")
from prior import write


def search(q):
    r = requests.get(
        "https://export.arxiv.org/api/query",
        params={"search_query": q, "max_results": 60},
        timeout=30,
    )
    import xml.etree.ElementTree as et

    for e in et.fromstring(r.content).findall("{*}entry"):
        title = " ".join(e.findtext("{*}title").split())
        print(e.findtext("{*}id"), title)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as ex:
        list(
            ex.map(
                search,
                [
                    'abs:"AS2UDS"',
                    'au:"Birkin" AND abs:"submillimetre"',
                    'abs:"CONDOR" AND abs:"ALMA"',
                ],
            )
        )
