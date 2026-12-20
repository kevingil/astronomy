"""Build a source index and report nearby candidates, including previous redshifts."""

from fetch import *
import math


def join(field, data):
    def tab(k):
        return data[field + "-" + k]

    def index(k, rank=False):
        rows = [
            t
            for key, records in data.items()
            if key.startswith(field + "-" + k) and key.split("-")[1][len(k) :].isdigit()
            for t in records
            if not rank or t["spe_rank"] == "0"
        ]
        out = {t["object_id"]: t for t in rows}
        assert len(out) == len(rows)
        return out

    ph = dict(MER=index("PHZ"), MOD=index("PHZD"))
    sp = dict(MER=index("SPE", True), MOD=index("SPED", True))
    deep = index("VISD")
    for t in ph:
        assert set(ph[t]) == {x["object_id"] for x in tab(t)}
        assert set(sp[t]) <= set(ph[t])
    assert set(ph["MER"]) == {x["object_id"] for x in tab("ESA")}
    assert set(ph["MOD"]) == set(deep)
    ls = {t["brickname"] + "-" + t["objid"]: t for t in tab("LZ")}
    for name in ("MER", "MOD", "LS", "DES", "NSC", "SIM", "NED"):
        for x in tab(name):
            ob = next(iter(x.values()))
            if name == "LS":
                ob = x["brickname"] + "-" + ob
            p, s = (ph[name][ob], sp[name].get(ob, {})) if name in ph else ({}, {})
            if name == "MOD":
                x = {**x, **deep[ob]}
            l = ls[ob] if name == "LS" else {}
            yield dict(
                field=field,
                survey=name,
                id=ob,
                ra=x["ra"],
                dec=x["dec"],
                z=x.get("z", x.get("rvz_redshift", l.get("z_spec", ""))),
                flag=x.get("flag", x.get("rvz_bibcode", l.get("maskbits", ""))),
                kind=x.get("type", x.get("otype", "")),
                vis_uJy=x.get("flux_vis_2fwhm_aper", ""),
                h_uJy=x.get("flux_h_templfit", ""),
                photo_z=p.get("phz_median", l.get("z_phot_median", "")),
                interval=p.get("phz_70_int", ""),
                phz_flags=p.get("phz_flags", ""),
                spe_z=s.get("spe_z", ""),
                rel=s.get("spe_z_rel", ""),
                prob=s.get("spe_z_prob", ""),
                **{
                    k: l.get(k, "")
                    for k in (
                        "ls_id",
                        "fracflux_r",
                        "shape_r",
                        "z_phot_l68",
                        "z_phot_u68",
                        "z_phot_median_i",
                        "z_phot_l68_i",
                        "z_phot_u68_i",
                    )
                },
                **{
                    k: x.get(k, "")
                    for k in (
                        "flux_g",
                        "flux_r",
                        "flux_i",
                        "flux_z",
                        "mag_auto_g",
                        "mag_auto_r",
                        "mag_auto_i",
                        "mag_auto_z",
                        "fluxerr_vis_2fwhm_aper",
                        "fluxerr_h_templfit",
                    )
                },
            )


def near(a, b, r=2):
    found = {}
    for t in read("catalog"):
        d = 3600 * math.hypot(
            (float(t["ra"]) - a) * math.cos(math.radians(b)), float(t["dec"]) - b
        )
        if d <= r:
            found[t["survey"], t["id"]] = (d, t)
    return sorted(found.values(), key=lambda x: x[0])


def trials():
    out = []
    for k, ids in [
        ("ne", [14, 223, 224, 226, 236, 250]),
        ("core", [186, 187, 188, 189, 190]),
    ]:
        for p in read("../muse/" + k + "-trials"):
            if int(p["id"]) not in ids:
                continue
            for d, t in near(float(p["ra"]), float(p["dec"]), 5):
                out.append(
                    dict(
                        trial=k + p["id"],
                        distance_arcsec=round(d, 3),
                        survey=t["survey"],
                        id=t["id"],
                        ra=t["ra"],
                        dec=t["dec"],
                        z=t["z"],
                        photo_z=t["photo_z"],
                        spe_z=t["spe_z"],
                        rel=t["rel"],
                    )
                )
    save("associations", out)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        data = load()
        rows = [t for field in targets for t in join(field, data)]
        save("catalog", rows)
        trials()
        print(len(rows), "rows including overlaps")
    else:
        for d, t in near(*map(float, sys.argv[1:])):
            print(f"{d:.3f}", *(f"{k}={v}" for k, v in t.items() if v))
