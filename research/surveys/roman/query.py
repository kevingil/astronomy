from pathlib import Path
import sys,json,hashlib,urllib.parse,io,requests,csv,math,time
from concurrent.futures import ThreadPoolExecutor
from astropy.time import Time
import numpy as np
def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def query(a,b,r,n=4000,page=1,method='filtered'):
    if method=='filtered':
        svc='Mast.Caom.Filtered.Position'
        params=dict(columns='obs_id,proposal_id,dataRights,filters,s_region,dataURL,t_min,t_obs_release,calib_level,instrument_name',position=f'{a}, {b}, {r}',filters=[dict(paramName='obs_collection',values=['ROMAN'])])
    else:
        svc='Mast.Caom.Cone'
        params=dict(ra=a,dec=b,radius=r)
    path='https://mast.stsci.edu/api/v0/invoke?'+urllib.parse.urlencode(dict(request=json.dumps(dict(service=svc,params=params,format='json',pagesize=n,page=page))))
    r=requests.get(path,timeout=65)
    r.raise_for_status()
    z=r.json()
    assert z.get('status')=='COMPLETE',str(z)[:120]
    return z,dict(url=path,sha=hashlib.sha256(r.content).hexdigest(),page=page,total=z['paging']['rowsTotal'],n=len(z['data']))
def pilot(job):
    k,a,b=job
    try:
        z,m=query(a,b,.00035,5)
        print(k,m['total'],str(z['data'][:1])[:270],flush=True)
        return dict(k=k,**m)
    except Exception as e:print(k,repr(e)[:155],flush=True)
if __name__=='__main__':
    jobs=[('control',58.5668791,-49.0480303),('242',62.80317584,-48.31678627),('192',63.5537346,-46.2073575),('379',62.8170103,-48.3168455),('226',62.814358,-48.317349),('4',63.549936,-46.208847)]
    with ThreadPoolExecutor(3) as pool:rows=[t for t in pool.map(pilot,jobs) if t]
    if rows:save('pilot.csv',rows)
