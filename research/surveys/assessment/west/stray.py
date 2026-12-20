from io import BytesIO

from astropy.io import fits

from fetch import cache, hashlib, json, requests, save

items = []
for i in [230227785, 230227782]:
    r = next(
        r
        for r in json.load(open(cache / f"products{i}.json"))["data"]
        if r["productFilename"].endswith("s3d.fits")
    )
    u = "https://mast.stsci.edu/api/v0.1/Download/file?uri=" + r["dataURI"]
    a = requests.get(u, headers={"Range": "bytes=0-31679"}, timeout=65)
    a.raise_for_status()
    h = fits.Header.fromfile(BytesIO(a.content))
    items.append(
        dict(
            name=r["productFilename"],
            url=u,
            sha256=hashlib.sha256(a.content).hexdigest(),
            **{
                key: h.get(key)
                for key in [
                    "EXP_TYPE",
                    "MSASTATE",
                    "BKGDTARG",
                    "EXPOSURE",
                    "IS_IMPRT",
                    "PATT_NUM",
                    "PATTTYPE",
                    "TARGNAME",
                    "NRS_NORM",
                    "NRS_REF",
                    "MSA_LEAK",
                    "NRS_LAMP",
                    "MSAMETFL",
                ]
            },
        )
    )
    print(
        [
            (k, h[k], h.comments[k])
            for k in h
            if "leak" in str(h.comments[k]).lower() or "leak" in str(h[k]).lower()
        ]
    )
save("calibration.csv", items)
