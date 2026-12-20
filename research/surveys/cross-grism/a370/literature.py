from programs import *
def extra():
    for i,s in enumerate(['creators.name:Iani AND ("WFSS" OR "grism" OR "3538")','"JWST" AND "3538" AND ("A370" OR "Abell 370" OR "Iani")','"A370" AND "redshift" AND ("lensing" OR "emission")']):
        yield 'dataextra'+str(i),'https://api.datacite.org/dois',dict(query=s,**{'page[size]':100})
    for i,s in enumerate(['(a Iani or a Rinaldi) and fulltext "3538" and date > 2023-12-01','(fulltext "A370" or fulltext "Abell 370") and fulltext "Iani" and date > 2024-03-01']):
        yield 'insextra'+str(i),'https://inspirehep.net/api/literature',dict(q=s,fields='titles,arxiv_eprints,dois',size=100)
    for i,s in enumerate(['"A370" AND "JWST"','"Iani" AND "grism"']):
        yield 'zenextra'+str(i),'https://zenodo.org/api/records',dict(q=s,size=10)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:res=list(p.map(lookup,extra()))
    store('literature-queries.csv',[t for t,_ in res])
    store('literature.csv',[r for _,ls in res for r in ls])
