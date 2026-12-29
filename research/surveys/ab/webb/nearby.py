"""Lower-resolution archival redshifts at the ALMA candidate."""

from cutouts import *


def query(name):
    q = dict(
        **{
            "-source": name,
            "-c": f"{ra:.9f} {dec:.9f}",
            "-c.rs": 3,
            "-out.all": "",
            "-out.max": 100,
        }
    )
    r = requests.get(
        "https://vizier.cds.unistra.fr/viz-bin/asu-tsv", params=q, timeout=45
    )
    print(name, r.status_code, len(r.content), flush=True)
    if r.ok:
        (cache / (name.replace("/", "-") + ".tsv")).write_bytes(r.content)
    return dict(
        name=name,
        url=r.url,
        status=r.status_code,
        sha=hashlib.sha256(r.content).hexdigest(),
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        save(
            "nearby",
            list(
                pool.map(
                    query,
                    [
                        "J/ApJS/225/27",
                        "J/ApJS/214/24",
                        "J/MNRAS/494/3828",
                        "J/ApJ/870/52",
                        "J/ApJ/920/86",
                        "J/ApJS/220/15",
                        "J/MNRAS/527/10604",
                    ],
                )
            ),
        )
