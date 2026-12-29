"""Reduce four archived catalog products to two fixed circles. Full inputs are not bundled."""

from common import *
from collections import Counter


def retrieve():
    old = base.parents[2] / "xrayhunt_runs/muse04/priority"
    paths = {}
    for r in read("sources"):
        p = old / r["product"]
        if not p.exists():
            p = cache / r["product"]
        assert download(r["url"], p) == r["sha256"], p
        paths[r["product"]] = p
    return paths


def add(rows, field, k, name, a, b, z="", phot="", mag="", flag=""):
    d = sep(a, b, *fields[field])
    if d > 35:
        return

    def pos(x):
        return float(x) if x and float(x) > 0 else ""

    rows.append(
        dict(
            field=field,
            catalog=k,
            id=name,
            ra=a,
            dec=b,
            r=round(d, 4),
            z_spec=pos(z),
            z_photo=pos(phot),
            mag_auto=mag,
            flag=flag,
        )
    )


def main():
    paths = retrieve()
    rows = []
    for k in ("PRIMER-N", "PRIMER-S", "UDS", "photoz"):
        if k == "photoz":
            with tarfile.open(paths[k], "r:gz") as arc:
                t = fits.getdata(
                    io.BytesIO(arc.extractfile("PRIMER-UDS_photoz.fits").read())
                )
        else:
            t = fits.getdata(paths[k], 1)
        ax, by = ("ALPHA_J2000", "DELTA_J2000") if k == "UDS" else ("RA", "DEC")
        for field, (x, y) in fields.items():
            idx = sep(t[ax], t[by], x, y) < 35
            for r in t[idx]:
                a, b = float(r[ax]), float(r[by])
                if k == "UDS":
                    add(
                        rows,
                        field,
                        k,
                        r["ID"],
                        a,
                        b,
                        r["z_spec"],
                        r["z_p"],
                        flag=f"good {r['Good']} best {r['Best']}",
                    )
                elif k == "photoz":
                    add(
                        rows,
                        field,
                        "ASTRODEEP",
                        r["ID"],
                        a,
                        b,
                        r["zspec"],
                        r["zphot"],
                        flag=r["flag"],
                    )
                else:
                    add(
                        rows,
                        field,
                        k,
                        r["NUMBER"],
                        a,
                        b,
                        mag=r["MAG_AUTO"],
                        flag=r["FLAG"],
                    )
    extras = []
    with gzip.open(paths["NIRSP"], "rt") as f:
        headers = next(f).strip().split(",")
        for line in f:
            _, _, a, b, _ = line.split(",", 4)
            if not 34.32 < float(a) < 34.44 or not -5.24 < float(b) < -5.16:
                continue
            t = dict(zip(headers, next(csv.reader([line]))))
            for field, (x, y) in fields.items():
                if sep(a, b, x, y) > 35:
                    continue
                extra = {
                    k: t[k]
                    for k in [
                        "file",
                        "srcid",
                        "ra",
                        "dec",
                        "grating",
                        "dataset",
                        "msaid",
                        "slitid",
                        "z_best",
                        "grade",
                        "zgrade",
                        "ztype",
                        "wmin",
                        "wmax",
                        "sn50",
                        "line_oiii",
                        "line_oiii_err",
                        "line_ha",
                        "line_ha_err",
                    ]
                    if k in t
                }
                extras.append(dict(field=field, **extra))
                add(
                    rows,
                    field,
                    "DJA",
                    t["file"],
                    a,
                    b,
                    t["z_best"],
                    flag=f"grade={t['grade']} zgrade={t['zgrade']} ztype={t['ztype']}",
                )
    save("catalog", sorted(rows, key=lambda v: (v["field"], v["r"])))
    save("spectra", extras)
    print(Counter((r["field"], r["catalog"]) for r in rows))


if __name__ == "__main__":
    main()
