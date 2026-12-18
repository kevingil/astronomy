import xml.etree.ElementTree as et

from fetch import cache, jobs, read

items = []
for r in read(cache / "xs.csv"):
    for tr in et.parse(cache / ("link" + r["obs_id"] + ".xml")).findall(".//{*}TR"):
        v = [t.text for t in tr if t.text]
        if (
            "#auxiliary" in v
            and "application/fits" in v
            and any(s.isdigit() and int(s) > 5e6 for s in v)
        ):
            items.append(("aux" + r["obs_id"] + ".fits", v[1]))
jobs("aux.csv", items, 7)
