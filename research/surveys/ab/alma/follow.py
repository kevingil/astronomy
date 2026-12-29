from concurrent.futures import ThreadPoolExecutor

from cubes import one
from discover import read, save


def candidate():
    item = max(read("broad"), key=lambda t: float(t["score"]))
    return [
        (t, ("candidate", item["ra"], item["dec"], 0.00035))
        for t in read("links")
        if t["name"].startswith(item["field"]) and "cube.I.pbcor.fits" in t["url"]
    ]


def run(items, stem):
    with ThreadPoolExecutor(2) as pool:
        save(stem, list(pool.map(lambda x: one(*x), items)))


if __name__ == "__main__":
    run(candidate(), "candidate")


def priors():
    rows = []
    for id_ in ["4138", "4139", "51519", "74281", "121436", "122463"]:
        t = next(
            t
            for t in read("../webb/predictions")
            if (t["id"] == id_ or t["id"].endswith("_" + id_ + ".spec.fits"))
            and t["in_band"] == "True"
        )
        spw = next(
            z["name"]
            for z in read("cubes")
            if z["name"].startswith(t["field"])
            and float(z["lo"]) < float(t["obs_GHz"]) < float(z["hi"])
        )
        rows.append(
            (
                next(
                    v
                    for v in read("links")
                    if v["name"] == spw and "cube.I.pbcor.fits" in v["url"]
                ),
                (id_, t["ra"], t["dec"], 0.00026),
            )
        )
    return rows


if __name__ == "__main__":
    run(priors(), "priors")
