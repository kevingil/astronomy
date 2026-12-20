from releases import *
import json,time
from datetime import datetime,timezone
dest=cache.parent/'more-muse'
dest.mkdir(exist_ok=True)
def cone(r):
    center=f"{r['ra']}, {r['dec']}, 0.001"
    filters=[dict(paramName='obs_collection',values=['JWST','HST']),dict(paramName='dataproduct_type',values=['image']),dict(paramName='dataRights',values=['PUBLIC'])]
    query=dict(service='Mast.Caom.Filtered.Position',params=dict(position=center,columns='obsid,obs_id,obs_collection,instrument_name,proposal_id,filters,t_exptime,dataRights',filters=filters),format='json',pagesize=5000,page=1)
    out=dest/(hashlib.sha256(center.encode()).hexdigest()[:18]+'.json')
    url=requests.Request('GET','https://mast.stsci.edu/api/v0/invoke',params=dict(request=json.dumps(query))).prepare().url
    rec=dict(target=r['target'],url=url,status='',sha='',total='',error='')
    data=[]
    try:
        if not out.exists():
            res=requests.get(url,timeout=75)
            rec['status']=res.status_code
            res.raise_for_status()
            d=res.json()
            assert d['status']=='COMPLETE',res.text[:200]
            out.write_bytes(res.content)
        rec.update(status=200,sha=hashlib.sha256(out.read_bytes()).hexdigest())
        items=json.loads(out.read_bytes())['data']
        rec['total']=len(items)
        data=[dict(target=r['target'],**t) for t in items]
    except Exception as e:
        rec['error']=repr(e)[:250]
    print(r['target'],rec['total'],rec['error'],flush=True)
    return rec,data
if __name__=='__main__':
    groups=read('groups.csv')
    test=cone(next(r for r in groups if r['target']=='LRDs-UDS'))
    assert any(t['instrument_name']=='NIRCAM/IMAGE' for t in test[1])
    with ThreadPoolExecutor(3) as pool:
        out=list(pool.map(cone,groups))
    save('footprints.csv',[r for r,_ in out])
    save('images.csv',[t for _,ts in out for t in ts])
    rows=[]
    for r,(rec,items) in zip(groups,out):
        nc=[t for t in items if t['instrument_name']=='NIRCAM/IMAGE']
        hst=[t for t in items if t['obs_collection']=='HST' and t['instrument_name'] in ('ACS/WFC','WFC3/IR','WFC3/UVIS')]
        rows.append(dict(r,nircam=len(nc),hst=len(hst),bands=' '.join(sorted(set(t['filters'] or '' for t in nc))),distinct_ids=len(set(r['ids'].split())),error=rec['error']))
    save('overlap.csv',rows)
