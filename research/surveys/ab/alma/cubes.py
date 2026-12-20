import hashlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from astropy.io import fits

from discover import cache, read, requests, save


def one(t, target=None):
    name = t["name"]
    field = name.split("-")[0]
    z = next(
        (t for t in read("../../next/alma") if t["target_name"] == field),
        {"s_ra": 0, "s_dec": 0},
    )
    x = float(z["s_ra"]) + 0.002
    y = float(z["s_dec"])
    url = t["url"].replace("dataPortal/", "soda/sync?ID=")
    tag = "POS" if field.endswith("42") else "CIRCLE"
    spec = f"{x:.7f} {y:.7f} 0.0004"
    q = {tag: ("CIRCLE " + spec if tag == "POS" else spec)}
    if target:
        label, ra, dec, radius = target
        q = {"CIRCLE": f"{float(ra):.9f} {float(dec):.9f} {radius}"}
        name += "-" + label
    dst = cache / (name + ".fits")
    row = dict(
        name=name,
        url=requests.Request("GET", url, params=q).prepare().url,
        bytes="",
        sha="",
        data_sha="",
        channels="",
        scale="",
        bmaj="",
        bmin="",
        lo="",
        hi="",
        step="",
        naxis1="",
        error="",
    )
    try:
        if not dst.exists():
            with requests.get(row["url"], stream=True, timeout=110) as res:
                res.raise_for_status()
                with dst.with_suffix(".tmp").open("wb") as out:
                    for part in res.iter_content(16384):
                        out.write(part)
                        if out.tell() > 155000000:
                            raise ValueError("oversized")
                dst.with_suffix(".tmp").rename(dst)
        with fits.open(dst) as hd:
            h = hd[0].header
            a = hd[0].data.squeeze()
            fr = (
                h["CRVAL3"] + (np.arange(len(a)) + 1 - h["CRPIX3"]) * h["CDELT3"]
            ) / 1e9
            assert a.shape[1] < 325 and h["SPECSYS"] == "LSRK" and h["CUNIT3"] == "Hz"
            row.update(
                bytes=dst.stat().st_size,
                sha=hashlib.sha256(dst.read_bytes()).hexdigest(),
                data_sha=hashlib.sha256(a.tobytes()).hexdigest(),
                channels=len(a),
                scale=h["CDELT2"] * 3600,
                bmaj=h["BMAJ"] * 3600,
                bmin=h["BMIN"] * 3600,
                lo=min(fr),
                hi=max(fr),
                step=abs(h["CDELT3"]) / 1e6,
                naxis1=h["NAXIS1"],
            )
    except Exception as e:
        row["error"] = repr(e)[:180]
    print(name, row["channels"], row["lo"], row["hi"], row["error"], flush=True)
    return row


if __name__ == "__main__":
    items = sorted(
        [i for i in read("links") if "cube.I.pbcor.fits" in i["url"]],
        key=lambda t: t["name"][-2:],
    )
    with ThreadPoolExecutor(3) as ex:
        out = []
        for v in ex.map(one, items):
            out.append(v)
            save("cubes", out)
