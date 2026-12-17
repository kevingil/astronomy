"""Refresh the ESO multi-night sample and screen by ESA JWST visits."""
from prior import *
from collections import Counter
import io,csv

def geturl(key,url):
    row=fetch((key,url))
    if row['status']!=200: return row,[]
    body=(cache/('prior-'+key)).read_text()
    if body.lstrip().startswith('<'):
        row['error']='Non-CSV response'
        return row,[]
    return row,list(csv.DictReader(io.StringIO(body)))

def check(group):
    name,items=group
    a,b=[sum(float(t[k]) for t in items)/len(items) for k in ['s_ra','s_dec']]
    q=tap('https://sky.esa.int/esasky-tap/tap/sync',f"SELECT TOP 1000 obs_id,instrument_name,dataproduct_type,s_ra,s_dec,em_min,em_max,s_fov,obs_release_date FROM observations.mv_v_jwst_obs_fdw WHERE 1=CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',{a},{b},0.10))")
    row,data=geturl('near-'+name.replace(' ','_'),q)
    nirspec=[r for r in data if 'NIRSPEC' in r['instrument_name'].upper()]
    nc=[r for r in data if 'NIRCAM' in r['instrument_name'].upper()]
    rec=dict(name=name,ra=a,dec=b,blocks=len(items),nights=len(set(int(float(t['t_min'])) for t in items)),observations=len(data),nircam=len(nc),nirspec=len(nirspec),status=row['status'],error=row['error'])
    return row,rec

if __name__=='__main__':
    eso,m=geturl('eso-multinight',read(base/'../next/queries.csv')[0]['url'])
    if not m: raise RuntimeError('ESO unavailable')
    m=[t for t in m if t['obs_collection']=='MUSE']
    groups={k:[r for r in m if r['target_name']==k] for k in sorted(set(t['target_name'] for t in m))}
    jobs=[(k,t) for k,t in groups.items() if len(set(int(float(r['t_min'])) for r in t))>=2 and not k.startswith(('ACT-','SPT-'))]
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(check,jobs))
    save(base/'multinight.csv',[r for _,r in rows])
    save(base/'multinight-requests.csv',[eso]+[r for r,_ in rows])
