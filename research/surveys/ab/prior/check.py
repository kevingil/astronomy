import sys

sys.path.insert(0, "../../next")
from prior import get, write, ThreadPoolExecutor

terms = {
    "AS2UDS": [
        "AS2UDS0116",
        "AS2UDS0116.0",
        "AS2UDS 0116",
        "UDS17159",
        "U4-17519",
        "021720.03-051305",
    ],
    "UDS": ["AS2UDS"],
    "NE": ["J041115.3-481900", "J0411−4819", "J0411-4819"],
}


def run(t):
    key, items = t
    return get((key, items, "INSPIRE"))


with ThreadPoolExecutor(3) as pool:
    results = list(pool.map(run, terms.items()))
write("searches", [r[0] for r in results])
write("papers", [p for r in results for p in r[1]])
