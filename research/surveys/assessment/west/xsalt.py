from astropy.io import fits

from fetch import cache, jobs, read, save, url

items = []
for r in read(cache / "xs.csv"):
    did = r["obs_publisher_did"]
    items.append(
        (
            "xs" + r["obs_id"] + ".fits",
            url("https://dataportal.eso.org/dataPortal/soda/sync", ID=did),
        )
    )
jobs("xs-soda.csv", items)
out = []
for name, _ in items:
    if (cache / name).exists():
        with fits.open(cache / name) as f:
            h = f[0].header
            out.append(
                dict(
                    file=name,
                    ext=str(f[1].data.shape),
                    type=f[1].name,
                    **{
                        k: h.get(k)
                        for k in [
                            "RA",
                            "DEC",
                            "PA",
                            "POSANG",
                            "PROG_ID",
                            "ESO ADA POSANG",
                            "ESO INS OPTI4 NAME",
                            "ESO TEL PARANG START",
                            "ESO TEL PARANG END",
                        ]
                    },
                )
            )
if out:
    save("xs-slit.csv", out)
