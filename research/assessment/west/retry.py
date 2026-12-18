from fetch import jobs, url

q = "SELECT TOP 200 instrument_name,obs_id,target_name,s_ra,s_dec,em_min,em_max,s_resolution FROM ivoa.ObsCore WHERE s_ra BETWEEN 36.105 AND 36.115 AND s_dec BETWEEN -47.195 AND -47.188 AND dataproduct_type='spectrum'"
jobs(
    "retry.csv",
    [
        (
            "eso-slits.csv",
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
