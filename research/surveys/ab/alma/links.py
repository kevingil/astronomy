import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

from discover import cache, read, requests, save


def links(t):
    x = requests.get(
        "https://almascience.eso.org/datalink/sync",
        params={"ID": t["obs_id"]},
        timeout=40,
    )
    label = t["target_name"] + "-" + t["obs_id"].split(".")[-1]
    (cache / (label + ".xml")).write_bytes(x.content)
    records = []
    for i in ET.fromstring(x.content).findall(".//{*}TR"):
        if i[1].text and ".fits" in i[1].text:
            records.append(
                dict(name=label, query=x.url, url=i[1].text, bytes=i[8].text)
            )
            print(label, i[1].text[-70:], i[8].text, flush=True)
    return records


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        save("links", [z for g in pool.map(links, read("alma")) for z in g])
