from fetch import cache, jobs, read, url

if __name__ == "__main__":
    q = "SELECT obs_publisher_did,obs_id,target_name,t_min,t_max,t_exptime,s_resolution,em_min,em_max,obs_release_date FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',36.10992,-47.19147),s_region) AND instrument_name='MUSE'"
    jobs(
        "muse-query.csv",
        [
            (
                "muse.csv",
                url(
                    "https://archive.eso.org/tap_obs/sync",
                    REQUEST="doQuery",
                    LANG="ADQL",
                    FORMAT="csv",
                    QUERY=q,
                ),
            )
        ],
    )
    items = []
    for r in read(cache / "muse.csv"):
        did = r["obs_publisher_did"]
        print(r)
        items.append(
            (
                r["obs_id"] + ".fits",
                url(
                    "https://dataportal.eso.org/dataPortal/soda/sync",
                    ID=did,
                    CIRCLE="36.11022 -47.19147 0.00165",
                    BAND="8.93e-7 9.32e-7",
                ),
            )
        )
    jobs("muse.csv", items)
