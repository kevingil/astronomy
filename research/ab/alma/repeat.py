import io

from cubes import one
from discover import csv, read, requests, save
from links import links


def query():
    q = """SELECT proposal_id,obs_id,target_name,s_ra,s_dec,frequency,member_ous_uid,t_exptime,t_min,t_max,obs_release_date FROM ivoa.obscore WHERE ((proposal_id='2024.1.00100.L' AND target_name='UDS17159') OR (proposal_id='2021.1.01291.S' AND target_name='U4-16442')) AND frequency BETWEEN 106.9 AND 108.5 AND dataproduct_type='cube' AND science_observation='T'"""
    r = requests.get(
        "https://almascience.eso.org/tap/sync",
        params=dict(REQUEST="doQuery", LANG="ADQL", QUERY=q, FORMAT="csv"),
        timeout=30,
    )
    r.raise_for_status()
    rows = list(csv.DictReader(io.StringIO(r.text)))
    print(rows, flush=True)
    save("repeat-obs", rows)
    return rows


if __name__ == "__main__":
    sources = [
        t for item in query() for t in links(item) if "cube.I.pbcor.fits" in t["url"]
    ]
    save("repeat-links", sources)
    target = max(read("broad"), key=lambda t: float(t["score"]))
    save(
        "repeat",
        [one(t, ("repeat", target["ra"], target["dec"], 0.00035)) for t in sources],
    )
