"""Independent sky-frequency coverage cross-check."""

from common import *
from urllib.parse import urlencode

fields = [
    "proposal_id",
    "target_name",
    "obs_id",
    "obs_release_date",
    "frequency_support",
    "member_ous_uid",
    "s_ra",
    "s_dec",
    "band_list",
    "em_min",
    "em_max",
    "s_fov",
    "t_exptime",
    "dataproduct_type",
    "data_rights",
]


def get(ft):
    q = f"SELECT {','.join(fields)} FROM ivoa.obscore WHERE proposal_id='2024.1.00100.L' AND target_name='{ft}' AND science_observation='T'"
    r = requests.get(
        "https://almascience.eso.org/tap/sync",
        params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q),
        timeout=45,
    )
    print(ft, r.status_code, len(r.content), r.text[:215])
    r.raise_for_status()
    t = list(csv.DictReader(io.StringIO(r.text)))
    save("radio-" + ft, t)
    return dict(
        field=ft, url=r.url, sha=hashlib.sha256(r.content).hexdigest(), n=len(t)
    )


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as pool:
        save("radio", list(pool.map(get, ["UDS16442", "UDS28473"])))
