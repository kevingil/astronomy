from fetch import jobs, url

q = "SELECT instrument_name,obs_id,obs_publisher_did,target_name,s_ra,s_dec,em_min,em_max,access_url FROM ivoa.ObsCore WHERE s_ra BETWEEN 36.105 AND 36.115 AND s_dec BETWEEN -47.195 AND -47.188 AND dataproduct_type='spectrum' AND em_min<9.14e-7 AND em_max>9.14e-7"
jobs(
    "xs-query.csv",
    [
        (
            "xs.csv",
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
