import xml.etree.ElementTree as et

from fetch import cache, jobs, read

items = [
    ("link" + r["obs_id"] + ".xml", r["access_url"]) for r in read(cache / "xs.csv")
]
jobs("xs-links.csv", items)
for name, _ in items:
    if not (cache / name).exists():
        continue
    for tr in et.parse(cache / name).findall(".//{*}TR"):
        print([t.text[:105] for t in tr if t.text][:6])
    break
