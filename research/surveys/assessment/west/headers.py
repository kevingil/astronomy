from fetch import cache, jobs, read, url

items = []
for r in read(cache / "xs.csv"):
    did = r["obs_publisher_did"].split("?")[-1]
    items.append(("hdr" + r["obs_id"] + ".txt", "https://archive.eso.org/hdr?" + did))
items.append(
    (
        "xstap.csv",
        url(
            "https://archive.eso.org/tap_obs/sync",
            REQUEST="doQuery",
            LANG="ADQL",
            FORMAT="csv",
            QUERY="SELECT TOP 1 * FROM dbo.raw WHERE instrument='XSHOOTER' AND ra BETWEEN 36.105 AND 36.115 AND dec BETWEEN -47.195 AND -47.188",
        ),
    )
)
jobs("headers.csv", items)
