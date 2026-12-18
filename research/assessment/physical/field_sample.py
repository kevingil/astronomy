from retrieve import cache
import requests, hashlib, csv
from concurrent.futures import ThreadPoolExecutor


def get(id):
    name = "field-" + id.replace("/", "-") + ".tsv"
    for domain in ("vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"):
        try:
            r = requests.get(
                f"https://{domain}/viz-bin/asu-tsv",
                params={"-source": id, "-out.max": 25000, "-out.all": 1},
                timeout=50,
            )
            if r.status_code == 200 and "#Table" in r.text:
                (cache / name).write_bytes(r.content)
                print(
                    name,
                    len(r.content),
                    [
                        (s[:95])
                        for s in r.text.splitlines()
                        if s.startswith(("#Title", "#Table"))
                    ][:10],
                    flush=True,
                )
                return [name, r.url, hashlib.sha256(r.content).hexdigest()]
            print(id, r.status_code, r.text[-100:])
        except Exception as e:
            print(e)


with ThreadPoolExecutor(3) as ex, open("fields.csv", "w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["file", "url", "hash"])
    w.writerows(
        filter(None, ex.map(get, ["J/A+A/624/A141", "J/A+A/670/A4", "J/A+A/608/A2"]))
    )
