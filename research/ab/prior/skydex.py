from pathlib import Path
import hashlib, sys, re, subprocess, json

sys.path.insert(0, "../../next")
from landscape import api, ThreadPoolExecutor, requests, yaml
from prior import write

head = sys.argv[1]
cache = Path(sys.argv[2])
tree = api("git/trees/" + head + "?recursive=1")
assert not tree["truncated"]
paths = [
    t
    for t in tree["tree"]
    if t["path"].startswith("findings/") and t["path"].endswith(".md")
]


def get(t):
    p = t["path"]
    dst = cache / p

    def ok(b):
        return (
            hashlib.sha1(b"blob " + str(len(b)).encode() + b"\0" + b).hexdigest()
            == t["sha"]
        )

    b = dst.read_bytes() if dst.exists() else b""
    if not ok(b):
        r = requests.get(
            f"https://raw.githubusercontent.com/macrogrants/skydex/{head}/{p}",
            timeout=30,
        )
        r.raise_for_status()
        b = r.content
        assert ok(b)
        dst.parent.mkdir(exist_ok=True, parents=True)
        dst.write_bytes(b)
    s = b.decode("utf-8-sig")
    terms = re.findall(
        r"0411.?(?:48|10|11|15)|0414.?(?:2|46)|116.28YT|UDS.?16442|UDS.?28473|AS2UDS.?0116|2024.1.00100.L|62[.]79[3-8]\d*|62[.]81[3-7]\d*",
        s,
        re.I,
    )
    return dict(path=p, sha=t["sha"], matches=" ".join(sorted(set(terms)))[:120])


with ThreadPoolExecutor(5) as pool:
    results = list(pool.map(get, paths))
write("skydex", results)
print(len(results), [r["path"] for r in results if r["matches"]][:10])
