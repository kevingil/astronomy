"""ALMA archive query at the MFS lead. Include every science product footprint."""

from cutouts import *


def query():
    columns = "proposal_id,target_name,obs_id,obs_release_date,frequency_support,member_ous_uid,s_ra,s_dec,band_list,em_min,em_max,s_fov,t_exptime,dataproduct_type,data_rights,access_url"
    q = f"SELECT {columns} FROM ivoa.obscore WHERE science_observation='T' AND 1=INTERSECTS(s_region,CIRCLE('ICRS',{ra},{dec},0.000055556))"
    r = requests.get(
        "https://almascience.eso.org/tap/sync",
        params=dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q),
        timeout=60,
    )
    print(r.status_code, len(r.content), r.text[:250])
    r.raise_for_status()
    t = list(csv.DictReader(io.StringIO(r.text)))
    print(
        sorted(
            set(
                (
                    r["proposal_id"],
                    r["target_name"],
                    r["band_list"],
                    r["s_fov"],
                    r["dataproduct_type"],
                )
                for r in t
            )
        )
    )
    save("archive-results", t)
    save(
        "archive",
        [dict(url=r.url, sha=hashlib.sha256(r.content).hexdigest(), n=len(t))],
    )


if __name__ == "__main__":
    query()
