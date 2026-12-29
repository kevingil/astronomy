from fetch import jobs, mast, url

items = [
    ("products" + str(i) + ".json", mast("Mast.Caom.Products", dict(obsid=str(i))))
    for i in [230225216, 230488363, 355432940]
]
items += [("fig.json", "https://api.figshare.com/v2/articles/34550424")]
for i, q in enumerate(
    [
        '"J0224-4711"',
        "Prieto-Jiménez quasar GA-NIFS companions",
        "ASPIRE OIII Wang Champagne quasar galaxies",
    ]
):
    items.append(
        (
            f"cross{i}.json",
            url(
                "https://api.crossref.org/works",
                query=q,
                rows=50,
                filter="from-pub-date:2025-01-01",
                select="DOI,title,published",
            ),
        )
    )
    items.append((f"zen{i}.json", url("https://zenodo.org/api/records", q=q, size=25)))
items += [
    (
        "pr.json",
        url(
            "https://api.datacite.org/dois",
            query='creators.name:"Prieto-Jiménez"',
            **{"page[size]": 100},
        ),
    ),
    (
        "ap.json",
        url(
            "https://api.datacite.org/dois",
            query="ASPIRE OIII quasars",
            **{"page[size]": 100},
        ),
    ),
]
for i, q in enumerate(["J0224", "Prieto-Jimenez", "ASPIRE"]):
    items.append(
        (
            f"arx{i}.xml",
            url(
                "https://export.arxiv.org/api/query",
                search_query=("au:" if i == 1 else "all:") + q,
                sortBy="submittedDate",
                sortOrder="descending",
                max_results=80,
            ),
        )
    )
jobs("other.csv", items)
