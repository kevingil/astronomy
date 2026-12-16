"""Fetch Euclid deep tile identifiers and independent Legacy Surveys DR10 cutout."""

from fetch import *
from urllib.parse import urlencode

A, B = 63.5506, -46.2075
sia = "https://irsa.ipac.caltech.edu/SIA?" + urlencode(
    dict(
        COLLECTION="euclid_dr1_deep_DpdMerBksMosaic",
        POS=f"CIRCLE {A} {B} 0.0001",
        RESPONSEFORMAT="CSV",
    )
)
q1 = sia.replace("euclid_dr1_deep_DpdMerBksMosaic", "euclid_DpdMerBksMosaic")
ls = "https://www.legacysurvey.org/viewer/fits-cutout?" + urlencode(
    dict(ra=A, dec=B, size=210, pixscale=0.2, layer="ls-dr10", bands="griz")
)


def fetch_img(job):
    k, u = job
    r = requests.get(u, timeout=45)
    r.raise_for_status()
    path = cache / k
    path.write_bytes(r.content)
    print(k, len(r.content), flush=True)
    return dict(name=k, url=u, sha256=hashlib.sha256(r.content).hexdigest())


if __name__ == "__main__":
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(2) as p:
        save(
            "act-inputs",
            list(
                p.map(
                    fetch_img,
                    [("ACT-SIA.csv", sia), ("ACT-LS.fits", ls), ("ACT-SIA-Q1.csv", q1)],
                )
            ),
        )
    obs = csv.DictReader((cache / "ACT-SIA.csv").open())
    tiles = [
        dict(key="ACT-" + k, url=o["access_url"])
        for o in obs
        if "deep_DpdMer" in o["obs_collection"]
        for k, n in [
            ("VIS", "BGSUB-MOSAIC-VIS"),
            ("H", "BGSUB-MOSAIC-NIR-H"),
            ("FLAG", "MOSAIC-VIS-FLAG"),
            ("RMS", "MOSAIC-VIS-RMS"),
        ]
        if n in o["access_url"]
    ]
    url = next(
        s["access_url"]
        for s in csv.DictReader((cache / "ACT-SIA-Q1.csv").open())
        if "BGSUB-MOSAIC-VIS" in s["access_url"]
    )
    save("act-tiles", tiles + [dict(key="ACT-Q1", url=url)])
