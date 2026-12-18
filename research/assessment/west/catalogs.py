from fetch import jobs, p, read, url

items = [
    ("alma.csv", read(p / "alma-query.csv")[0]["url"]),
    ("p4691.pdf", "https://www.stsci.edu/jwst/phase2-public/4691.pdf"),
]
for name, site, table, columns in [
    (
        "simbad",
        "simbad.idia.ac.za/simbad/sim-tap",
        "basic",
        "main_id,ra,dec,otype,rvz_redshift",
    ),
    ("ned", "ned.ipac.caltech.edu/tap", "NEDTAP.objdir", "objname,ra,dec,z"),
    (
        "simbad2",
        "simbad.cds.unistra.fr/simbad/sim-tap",
        "basic",
        "main_id,ra,dec,otype,rvz_redshift",
    ),
]:
    items.append(
        (
            name + ".csv",
            url(
                "https://" + site + "/sync",
                request="doQuery",
                lang="ADQL",
                format="csv",
                query=f"SELECT {columns} FROM {table} WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',36.10992,-47.19147,0.003))",
            ),
        )
    )
for i, host in enumerate(["vizier.cfa.harvard.edu", "vizier.cds.unistra.fr"]):
    for j, src in enumerate(["VII/292", "I/355/gaiadr3", "II/371", "VII/294"]):
        items.append(
            (
                f"viz{i}-{j}.tsv",
                url(
                    "https://" + host + "/viz-bin/asu-tsv",
                    **{
                        "-source": src,
                        "-c": "36.10992 -47.19147",
                        "-c.rs": "10.8",
                        "-out.add": "_r,_RAJ,_DEJ",
                        "-out.max": "100",
                    },
                ),
            )
        )
jobs("catalogs.csv", items)
