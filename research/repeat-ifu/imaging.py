from inventory import *
from concurrent.futures import ThreadPoolExecutor
def lookup(job):
    i,r=job
    req=dict(service='Mast.Caom.Cone',params=dict(ra=float(r['ra']),dec=float(r['dec']),radius=.00025),format='json',pagesize=5000,page=1)
    q=requests.get('https://mast.stsci.edu/api/v0/invoke',params={'request':json.dumps(req)},timeout=120)
    q.raise_for_status()
    data=q.json()
    assert data['status']=='COMPLETE'
    rows=[dict(idx=i,**{k:t[k] for k in ['obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']}) for t in data['data'] if t['obs_collection'] in ['HST','JWST'] and t['dataproduct_type']=='image']
    print(i,len(rows),flush=True)
    return dict(idx=i,ra=r['ra'],dec=r['dec'],url=q.url,total=len(data['data']),sha=hashlib.sha256(q.content).hexdigest()),rows

if __name__=='__main__':
    trials=read('results.csv')
    jobs=[(i,next(t for t in trials if t['idx']==str(i) and t['repeat']=='1')) for i in (4,8,0,10,14)]
    with ThreadPoolExecutor(3) as pool:
        out=list(pool.map(lookup,jobs))
    save('mast-queries.csv',[r for r,_ in out])
    save('mast.csv',[t for _,ts in out for t in ts])
