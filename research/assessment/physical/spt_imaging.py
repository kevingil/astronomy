from retrieve import cache, cat, csv, ThreadPoolExecutor
from vis import cut


def load(r):
    actual = cut((r["band"], r["url"]))
    for k in ["sha", "header_sha", "cutout"]:
        assert r[k] == actual[k]
    print(r["band"], actual["sha"][:10])


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(load, csv.DictReader(open(cat / "sw-ranges.csv"))))
