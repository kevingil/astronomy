from xml.etree import ElementTree as et

from fetch import cache, jobs, read

names = set()
for r in read("links.csv")[1:]:
    for line in et.parse(cache / r["name"]).findall(".//{*}TR"):
        s = (line[1].text or "").split("/")[-1]
        if not s.startswith("member."):
            continue
        if (
            s.endswith("mfs.I.pbcor.fits")
            and "X37b0" not in s
            or s.endswith("mfs.I.selfcal.pbcor.fits")
            or s.endswith("spw29.cube.I.selfcal.pbcor.fits")
        ):
            names.add(s)
items = [
    (
        s,
        "https://almascience.eso.org/soda/sync?ID="
        + s
        + "&CIRCLE=36.110220000+-47.191470000+"
        + ("0.004" if "X37b0" in s else "0.00128"),
    )
    for s in sorted(names)
]
jobs("mm.csv", items)
