"""Use smaller unfiltered cones where the original filtered query timed out."""
from footprints import *
def retry(g):
    a,b=float(g['ra']),float(g['dec'])
    req=dict(service='Mast.Caom.Cone',params=dict(ra=a,dec=b,radius=.0005),format='json',pagesize=5000,page=1)
    url=requests.Request('GET','https://mast.stsci.edu/api/v0/invoke',params=dict(request=json.dumps(req))).prepare().url
    rec=dict(target=g['target'],url=url,status='',sha='',total='',error='')
    out=[]
    try:
        r=requests.get(url,timeout=120)
        rec['status']=r.status_code
        r.raise_for_status()
        data=r.json()
        assert data['status']=='COMPLETE'
        rec.update(sha=hashlib.sha256(r.content).hexdigest(),total=len(data['data']))
        out=[dict(target=g['target'],**{k:t[k] for k in ['obsid','obs_collection','proposal_id','instrument_name','t_exptime','filters','dataRights','obs_id']}) for t in data['data'] if t['obs_collection'] in ['HST','JWST'] and t['dataproduct_type']=='image' and t['dataRights']=='PUBLIC']
    except Exception as e:rec['error']=str(e)[:130]
    print(g['target'],len(out),rec['error'],flush=True)
    return rec,out
if __name__=='__main__':
    groups=[g for g in read('groups.csv') if g['target'] in ['SPT-CLJ2040-fieldW','eRASS1J050129.5-073309']]
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(retry,groups))
    save('retry.csv',[r for r,_ in out])
    images=[r for _,rs in out for r in rs]
    if images:save('retry-images.csv',images)
