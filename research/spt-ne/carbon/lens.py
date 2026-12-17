from deep import *
def searches():
    for label,query in [('Q1','title euclid AND (title lensing OR title lenses) AND (title Q1 OR title quick)'),('DR1','title euclid AND (title lensing OR title lenses) AND (title DR1 OR title "Release 1")'),('catalog','title "lenses" AND fulltext "0411-4819"'),('ACT','fulltext "J0411.2-4819" AND (fulltext "arc" OR fulltext "MUSE")')]:
        yield 'C95-papers-'+label,make('https://inspirehep.net/api/literature',q=query,fields='titles,arxiv_eprints,dois,external_system_identifiers',size=150)
    yield 'C95-lenses',tap('https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync',"SELECT TOP 200 table_name,description FROM TAP_SCHEMA.tables WHERE LOWERCASE(description) LIKE '%euclid%' AND LOWERCASE(description) LIKE '%lens%'")
    yield 'C95-plane',tap(api,"SELECT TOP 100 productid,creatorid,dataproducttype,energy_bandpassname,provenance_name FROM euclid.plane_euclid_dr1 WHERE 1=CONTAINS(POINT('ICRS',62.819737,-48.315922),poly)")
    yield 'C95-datatypes',tap(api,"SELECT DISTINCT dataproducttype,productid FROM euclid.plane_euclid_dr1")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('lens-queries.csv',list(p.map(fetch,searches())))
