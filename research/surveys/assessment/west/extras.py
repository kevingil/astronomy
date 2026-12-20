from xml.etree import ElementTree as et

from fetch import cache, jobs, read, url

if __name__ == "__main__":
    items = [
        (
            "ned2.csv",
            url(
                "https://ned.ipac.caltech.edu/tap/sync",
                REQUEST="doQuery",
                LANG="ADQL",
                FORMAT="csv",
                QUERY="SELECT TOP 20 * FROM NEDTAP.objdir WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',36.10992,-47.19147,0.003))",
            ),
        )
    ]
    for row in read(cache / "alma.csv"):
        if row["obs_release_date"] > "2026-12-18":
            continue
        items.append(
            (
                row["obs_id"].replace("/", "_") + ".xml",
                url("https://almascience.eso.org/datalink/sync", ID=row["obs_id"]),
            )
        )
    jobs("links.csv", items)
    links = set()
    for f, _ in items[1:]:
        if not (cache / f).exists():
            continue
        for line in et.parse(cache / f).findall(".//{*}TR"):
            s = (line[1].text or "").split("/")[-1]
            if s.endswith(".fits") and "pbcor" in s:
                links.add(s)
    print(*sorted(links), sep="\n")
