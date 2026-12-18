from retrieve import cache, cat, csv, requests, hashlib, ThreadPoolExecutor
from astropy.io import fits
import bz2, io, json, math

base = "https://archive.gemini.edu/"


def get(p):
    f = cache / p.replace("/", "_")
    if not f.exists():
        r = requests.get(base + p, timeout=40)
        r.raise_for_status()
        f.write_bytes(r.content)
    return f.read_bytes()


def obs(name):
    r = json.loads(get("jsonsummary/" + name))[0]
    return dict(
        file=r["name"],
        mask=r["focal_plane_mask"],
        disp=r["disperser"],
        center=r["central_wavelength"],
    )


if __name__ == "__main__":
    ids = [
        t["observationID"]
        for t in csv.DictReader(open(cat / "SW-GMOS.csv"))
        if t["dataProductType"] == "spectrum"
    ]
    with ThreadPoolExecutor(4) as ex:
        rows = list(ex.map(obs, ids))
    for row in rows:
        row["metadata"] = (
            base
            + "jsonsummary/"
            + next(
                k
                for k in ids
                if json.loads(get("jsonsummary/" + k))[0]["name"] == row["file"]
            )
        )
    with open("gmos.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    slits = []
    for key in sorted(set(r["mask"] for r in rows)):
        path = "file/" + key + ".fits"
        try:
            b = get(path)
        except requests.HTTPError as error:
            if error.response.status_code != 404:
                raise
            print(key, "mask unavailable", flush=True)
            continue
        b = bz2.decompress(b) if b[:2] == b"BZ" else b
        with fits.open(io.BytesIO(b)) as h:
            assert h[1].header["MASK_PA"] == 0
            for name, ra, dec in [
                ("A", 62.79612676, -48.32793786),
                ("B", 62.79437212, -48.32654893),
            ]:

                def offset(s):
                    # Conservative lower bound. Ignore slit length along the slit for untilted slits.
                    cross = (
                        (float(s["RA"]) * 15 - ra) * math.cos(math.radians(dec)) * 3600
                    )
                    return abs(cross) - float(s["SLITSIZE_X"]) / 2

                near = [
                    s
                    for s in h[1].data
                    if abs(float(s["DEC"]) - dec) * 3600 < 20 and s["SLITTILT"] == 0
                ]
                s = min(near, key=offset)
                slits.append(
                    dict(
                        mask=key,
                        position=name,
                        id=s["ID"],
                        width=s["SLITSIZE_X"],
                        cross_clearance=round(offset(s), 3),
                        url=base + path,
                        sha=hashlib.sha256(b).hexdigest(),
                    )
                )
    with open("slits.csv", "w") as f:
        w = csv.DictWriter(f, slits[0], lineterminator="\n")
        w.writeheader()
        w.writerows(slits)
