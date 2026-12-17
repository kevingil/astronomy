from papers import *
def url(service,**kw):return requests.Request('GET',service,params=kw).prepare().url
def queries():
    for tag,a,b,key in [('west',36.109934,-47.191476,'J0224-4711'),('south',5.13088,-36.89525,'J0020-3653')]:
        yield tag+'-ned',url('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=f'{a}d',lat=f'{b}d',radius=.09,of='xml_main')
        for k,s in [('simbad.cfa.harvard.edu','sim'),('simbad.cds.unistra.fr','cds')]:
            yield tag+'-'+s,url('https://'+k+'/simbad/sim-tap/sync',REQUEST='doQuery',LANG='ADQL',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.0015))",FORMAT='csv')
        for k,s in [('vizier.cfa.harvard.edu','viz'),('vizier.cds.unistra.fr','viz2')]:
            yield tag+'-'+s,url('https://'+k+'/viz-bin/asu-tsv',**{'-c':f'{a} {b}','-c.rs':4,'-out.max':250,'-out.add':'_r,_RAJ,_DEJ','-sort':'_r'})
        yield tag+'-arxiv',url('https://export.arxiv.org/api/query',search_query='all:"'+key+'"',max_results=60)
        yield tag+'-openalex',url('https://api.openalex.org/works',search='"'+key+'" AND "NIRSpec"',per_page=50)
        yield tag+'-crossref',url('https://api.crossref.org/works',**{'query.title':key,'rows':12,'select':'title,DOI'})
        yield tag+'-s2',url('https://api.semanticscholar.org/graph/v1/paper/search/bulk',query='"'+key+'"',fields='title,year,externalIds')
    for key,q in [('prog','fulltext "4691" and fulltext "quasar" and fulltext "NIRSpec"'),('J0224','(fulltext "J0224" or fulltext "022426") and fulltext "quasar" and fulltext "companion"'),('J0020','(fulltext "J0020" or fulltext "002025") and fulltext "quasar" and fulltext "companion"'),('GTO','fulltext "1222" and fulltext "Willott" and fulltext "quasar" and fulltext "NIRSpec"'),('aspire','title ASPIRE and title quasar')]:
        yield key,url('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints',size=150)
    for i in [4691,4528,1222]:
        yield str(i),f'https://www.stsci.edu/jwst-program-info/download/jwst/pdf/{i}/'
def get(job):
    name,link=job
    out=cache/('priority-'+name)
    row=dict(service=name,url=link,utc=datetime.now(timezone.utc).isoformat(),status='',sha='',bytes='',error='')
    try:
        r=requests.get(link,timeout=55)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
        out.write_bytes(r.content)
        r.raise_for_status()
    except Exception as e:row['error']=str(e)[:125]
    print(name,row['bytes'],row['status'],flush=True)
    return row
if __name__=='__main__':
    with ThreadPoolExecutor(4) as p:save('priority.csv',list(p.map(get,queries())))
