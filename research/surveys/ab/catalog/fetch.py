"""Replay successful archive requests. Raw responses stay in the disposable cache."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, requests, hashlib, io, sys
from astropy.io.votable import parse_single_table

targets = {
    "NE": (62.814926, -48.315190),
    "SW": (62.798511, -48.327225),
    "ACT": (63.547849, -46.208236),
}
cache = Path(__file__).resolve().parents[3] / "xrayhunt_runs/ab/catalog"


def save(name, rows):
    if rows:
        with open(name + ".csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)


def read(name):
    with open(name + ".csv") as f:
        return list(csv.DictReader(f))


def retrieve(r):
    key = r["field"] + "-" + r["service"]
    p = cache / key
    if not p.is_file():
        resp = requests.get(r["url"], timeout=75)
        resp.raise_for_status()
        p.write_bytes(resp.content)
    data = p.read_bytes()
    if hashlib.sha256(data).hexdigest() != r["sha"]:
        print("Response differs from archived hash", key, file=sys.stderr)
    if r["service"] == "NED":
        t = parse_single_table(io.BytesIO(data)).to_table()
        rows = [
            dict(
                id=str(x["main_col2"]),
                ra=x["main_col3"],
                dec=x["main_col4"],
                type=x["main_col5"],
                z=str(x["main_col7"]),
                flag=str(x["main_col8"]),
            )
            for x in t
        ]
    elif "asu-tsv" in r["url"]:
        assert data.count(b"#Table") == int(r["rows"])
        Path(key + ".tsv").write_bytes(
            b"\n".join(x.rstrip() for x in data.splitlines()).rstrip() + b"\n"
        )
        return key, []
    else:
        assert not data.lstrip().startswith(b"<"), key
        rows = list(csv.DictReader(io.StringIO(data.decode())))
    if len(rows) != int(r["rows"]):
        raise ValueError(f"{key} archive row count changed, review before rebuilding")
    if r["service"] in ("MER", "GMOS"):
        save(key, rows)
    return key, rows


def load():
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        return dict(pool.map(retrieve, read("requests")))
