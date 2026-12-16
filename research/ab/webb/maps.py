"""Inventory FITS products for overlapping independent ALMA programs."""

from archive import *
import xml.etree.ElementTree as ET


def links(t):
    x = requests.get(
        "https://almascience.eso.org/datalink/sync",
        params={"ID": t["obs_id"]},
        timeout=45,
    )
    x.raise_for_status()
    records = []
    for i in ET.fromstring(x.content).findall(".//{*}TR"):
        if i[1].text and ".fits" in i[1].text and "cube" not in i[1].text:
            records.append(
                dict(
                    target=t["target_name"],
                    proposal=t["proposal_id"],
                    band=t["band_list"],
                    query=x.url,
                    url=i[1].text,
                    bytes=i[8].text,
                )
            )
            print(t["target_name"], i[1].text[-70:], i[8].text, flush=True)
    return records


if __name__ == "__main__":
    rows = {
        t["obs_id"]: t
        for t in read("archive-results")
        if t["data_rights"] == "Public" and t["proposal_id"] != "2024.1.00100.L"
    }
    with ThreadPoolExecutor(4) as pool:
        save("maps", [z for g in pool.map(links, rows.values()) for z in g])
