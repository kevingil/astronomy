"""Fixed follow-up slices for ACT 200, plus a view of the 8000 Å doublet."""

from get import *

windows = dict(
    O3=(8505, 8626),
    weak=(8424, 8544),
    Hb=(8256, 8376),
    Hg=(7366, 7486),
    O2=(6316, 6436),
    red=(7940, 8060),
)


def download(job):
    j, k = job
    t = inventory("act")[j]
    a, b, _ = fields["act"]
    lo, hi = windows[k]
    url = (
        requests.Request(
            "GET",
            "https://dataportal.eso.org/dataPortal/soda/sync",
            params=dict(
                ID=t["access_url"].split("ID=")[-1],
                CIRCLE=f"{a} {b} 0.0057",
                BAND=f"{lo}e-10 {hi}e-10",
            ),
        )
        .prepare()
        .url
    )
    dst = cache / f"act-{j}-{k}.fits"
    for attempt in range(3):
        try:
            if not dst.exists():
                r = requests.get(url, timeout=65)
                r.raise_for_status()
                assert r.content.startswith(b"SIMPLE")
                dst.write_bytes(r.content)
            with fits.open(dst) as hd:
                h = hd[0].header
                a = hd["DATA"].data
                raw = " ".join(h[z] for z in h if z.startswith("PROV"))
                assert raw == t["raw"] and a.shape[1:] == (206, 206)
                v = (
                    WCS(hd["DATA"].header).spectral.pixel_to_world_values(
                        np.arange(len(a))
                    )
                    * 1e10
                )
                print(j, k, round(v[0], 3), len(a), flush=True)
                return dict(
                    key=f"{j}-{k}",
                    obs=t["obs_id"],
                    date=h["DATE-OBS"],
                    url=url,
                    raw=raw,
                    start=round(v[0], 6),
                    planes=len(v),
                    science_sha=hashlib.sha256(a.tobytes()).hexdigest(),
                )
        except Exception:
            if attempt == 2:
                raise


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        save(
            "act-checks.csv",
            list(pool.map(download, [(j, k) for k in windows for j in range(5)])),
        )
