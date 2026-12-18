from fetch import cache, jobs, json, mast, url

items = [
    (
        f"products{r['obsid']}.json",
        mast("Mast.Caom.Products", dict(obsid=str(r["obsid"]))),
    )
    for r in json.load(open(cache / "mast.json"))["data"][-2:]
]
items += [
    (
        "sky.fits",
        "https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/jw04691-o002_t002_nirspec_g395h-f290lp_s3d.fits",
    )
]
for tag, tap, table in [
    ("eso", "https://archive.eso.org/tap_obs/sync", "ivoa.ObsCore"),
    ("cadc", "https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync", "ivoa.ObsCore"),
]:
    items.append(
        (
            tag + ".csv",
            url(
                tap,
                REQUEST="doQuery",
                LANG="ADQL",
                FORMAT="csv",
                QUERY=f"SELECT TOP 500 collection, instrument_name,dataproduct_type,target_name,s_ra,s_dec,s_resolution,em_min,em_max FROM {table} WHERE 1=CONTAINS(POINT('ICRS',36.10992,-47.19147),s_region)".replace(
                    "collection,", "obs_collection,"
                ),
            ),
        )
    )
items += [
    (
        "oa2.json",
        url(
            "https://api.openalex.org/works",
            search="J0224-4711 NIRSpec companion",
            per_page=40,
        ),
    ),
    (
        "cr2.json",
        url(
            "https://api.crossref.org/works",
            **{"query.bibliographic": "ASPIRE J0224-4711 4691 OIII", "rows": 18},
        ),
    ),
]
jobs("archive.csv", items)
