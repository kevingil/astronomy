from fetch import jobs, url

q = "SELECT TOP 200 instrument_name,obs_id,target_name,s_ra,s_dec,em_min,em_max,s_resolution FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',36.10992,-47.19147,0.003)) AND dataproduct_type='spectrum'"
items = [
    (
        "slits.csv",
        url(
            "https://archive.eso.org/tap_obs/sync",
            REQUEST="doQuery",
            LANG="ADQL",
            FORMAT="csv",
            QUERY=q,
        ),
    ),
    (
        "gem.json",
        "https://archive.gemini.edu/jsonsummary/ra=36.10992/dec=-47.19147/sr=20/NotFail/science",
    ),
    (
        "cadcretry.csv",
        url(
            "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync",
            REQUEST="doQuery",
            LANG="ADQL",
            FORMAT="csv",
            QUERY=q,
        ),
    ),
]
for i, term in enumerate(["ASPIRE", "J0224-4711", "Q-IFU", "GA-NIFS"]):
    items.append(
        (
            f"cat{i}.tsv",
            url(
                "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv",
                **{
                    "-words": term,
                    "-meta.all": "1",
                    "-meta.max": "100",
                    "-out.max": "1",
                    "-c": "36.10992 -47.19147",
                    "-c.rs": "5",
                },
            ),
        )
    )
for i, q in enumerate(
    [
        'fulltext "4691" and fulltext "J0224"',
        'fulltext "J0224" and fulltext "NIRSpec"',
        'fulltext "J0224" and fulltext "Ly-alpha"',
    ]
):
    items.append(
        (
            f"last{i}.json",
            url(
                "https://inspirehep.net/api/literature",
                q=q,
                size=100,
                fields="titles,arxiv_eprints,earliest_date,abstracts",
            ),
        )
    )
jobs("finalsearch.csv", items)
