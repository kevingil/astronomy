from prep import *
def jobs():
    for i,s in enumerate(['fulltext "REBELS-25" and (fulltext "7.07" or fulltext "7.074" or fulltext "7.075")','fulltext "6036" and (fulltext "REBELS-25" or fulltext "UVISTA-Y-003")','fulltext "REBELS-25" and (fulltext "companion" or fulltext "protocluster")','title REBELS and (title JWST or title disk or title companions)']):
        yield 'inspire'+str(i),'https://inspirehep.net/api/literature',dict(q=s,fields='titles,arxiv_eprints,dois',size=100)
    for n in ['3','9']:
        q=next(r for r in table('trials.csv') if r['id']==n)
        a,b=q['ra'],q['dec']
        yield 'sim'+n,'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.002))")
        yield 'ned'+n,'https://ned.ipac.caltech.edu/cgi-bin/objsearch',dict(search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=a+'d',lat=b+'d',radius=.12,of='xml_main')
    yield 'datacite','https://api.datacite.org/dois',dict(query='"REBELS-25" AND "JWST"',**{'page[size]':80})
def get(job):
    name,url,par=job
    row=dict(key=name,url=requests.Request('GET',url,params=par).prepare().url,status='',sha='',error='')
    papers=[]
    try:
        r=requests.get(url,params=par,timeout=75)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        (folder/name).write_bytes(r.content)
        r.raise_for_status()
        if name.startswith('inspire'):
            for t in r.json()['hits']['hits']:
                m=t['metadata']
                papers.append(dict(key=name,title=m['titles'][0]['title'],ref=m.get('arxiv_eprints',[{}])[0].get('value',t['id'])))
        if name=='datacite':
            for t in r.json()['data']:
                papers.append(dict(key=name,title=t['attributes']['titles'][0]['title'],ref=t['id']))
    except Exception as e:row['error']=str(e)[:120]
    return row,papers
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:out=list(pool.map(get,jobs()))
    store('prior.csv',[t for t,_ in out])
    store('papers.csv',[t for _,lst in out for t in lst])
