"""Nearest catalog and spectroscopy checks for all saved positive and negative blind peaks."""

from common import *
from matplotlib.path import Path as Polygon


def main():
    rows = []
    for field, (x, y) in fields.items():
        groups = {}

        def add(k, r):
            groups.setdefault(k, []).append(r)

        for r in read("catalog"):
            if r["field"] == field:
                add(r["catalog"].split("-")[0], r)
        for r in read("x1d"):
            if r["field"] == field and r["status"] == "ok":
                add("x1d", dict(**r, id=r["product"]))
        polygons = []
        for r in read("coverage-" + field):
            if r["instrument_name"] != "NIRSPEC/MSA":
                continue
            p = np.array(r["position_bounds"].split()[1:], float).reshape(-1, 2)
            polygons.append((r["productID"], Polygon(p)))
        coords = {
            k: np.array([(r["ra"], r["dec"]) for r in g], float).T
            for k, g in groups.items()
        }
        for src in ["broad", "cubes-peaks", "candidate-peaks", "priors-peaks"]:
            for i, t in enumerate(read("../alma/" + src)):
                if t.get("field", t.get("name", "").split("-")[0]) != field:
                    continue
                a, b = float(t["ra"]), float(t["dec"])
                row = dict(
                    field=field, file=src, row_index=i, ra=a, dec=b, score=t["score"]
                )
                for k in ("UDS", "ASTRODEEP", "PRIMER", "DJA", "x1d"):
                    d = sep(*coords[k], a, b)
                    r = groups[k][d.argmin()]
                    row[k + "_id"] = r["id"]
                    row[k + "_sep"] = round(min(d), 5)
                    if k in ["UDS", "ASTRODEEP", "DJA"]:
                        row[k + "_spec"] = r["z_spec"]
                row["bounds_containing_peak"] = " ".join(
                    n for n, p in polygons if p.contains_point([a, b])
                )
                rows.append(row)
    save("matches", rows)
    for t in rows:
        if t["file"] == "broad" and (
            t["PRIMER_sep"] < 0.2 or t["x1d_sep"] < 1 or t["bounds_containing_peak"]
        ):
            print(
                t["score"],
                t["PRIMER_sep"],
                t["UDS_sep"],
                t["x1d_sep"],
                t["bounds_containing_peak"][:50],
            )


if __name__ == "__main__":
    main()
