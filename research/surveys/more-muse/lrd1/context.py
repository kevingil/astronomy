from prepare import *
from astropy.coordinates import SkyCoord
import csv
def jobs():
    for i,s in enumerate(['fulltext "116.28RR"','fulltext "Abell 2744" and fulltext "MUSE" and (fulltext "new redshifts" or fulltext "emission line") and date > 2025-01-01','fulltext "A2744" and fulltext "MUSE" and fulltext "little red dots" and date > 2025-01-01']):
        yield 'ins'+str(i),'https://inspirehep.net/api/literature',dict(q=s,fields='titles,arxiv_eprints,dois',size=100)
    for i,s in enumerate(['"116.28RR"','"Abell 2744" AND "MUSE" AND ("catalog" OR "catalogue")']):
        yield 'data'+str(i),'https://api.datacite.org/dois',dict(query=s,**{'page[size]':100})
    cmd=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{gs.a},{gs.b},0.006))"
    yield 'simbad','https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=cmd)
def run(job):
    name,url,params=job
    r=dict(key=name,url=requests.Request('GET',url,params=params).prepare().url,status='',sha='',total='',error='')
    refs=[]
    try:
        resp=requests.get(url,params=params,timeout=60)
        r.update(sha=hashlib.sha256(resp.content).hexdigest(),status=resp.status_code)
        resp.raise_for_status()
        if name=='simbad':
            rows=list(csv.DictReader(io.StringIO(resp.text)))
            r['total']=len(rows)
            if rows:save('simbad.csv',rows)
        else:
            d=resp.json()
            if name.startswith('data'):
                r['total']=d['meta']['total']
                for q in d['data']:refs.append(dict(key=name,title=q['attributes']['titles'][0]['title'],ref=q['id']))
            else:
                r['total']=d['hits']['total']
                for q in d['hits']['hits']:
                    m=q['metadata']
                    refs.append(dict(key=name,title=m['titles'][0]['title'],ref=m.get('arxiv_eprints',[{}])[0].get('value',q['id'])))
    except Exception as e:r['error']=str(e)[:130]
    return r,refs
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:out=list(p.map(run,jobs()))
    save('queries.csv',[t for t,_ in out])
    refs=[v for _,rows in out for v in rows]
    if refs:save('references.csv',refs)
