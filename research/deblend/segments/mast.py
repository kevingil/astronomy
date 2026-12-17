from products import *
from collections import Counter
def search():
    ra,dec=62.80317584,-48.31678627
    for k,req in [('242',dict(service='Mast.Caom.Cone',params=dict(ra=ra,dec=dec,radius=.0015),format='json',pagesize=5000,page=1)),
      ('roman',dict(service='Mast.Caom.Filtered',params=dict(columns='obs_collection,obs_id,proposal_id,instrument_name,s_ra,s_dec,s_region',filters=[dict(paramName='obs_collection',values=['ROMAN']),dict(paramName='proposal_id',values=['1062','01062'])]),format='json',pagesize=5000,page=1))]:
        yield k,make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    yield 'hubble',make('https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/summary.json',ra=ra,dec=dec,radius=.0015)
def get(job):
    k,url=job
    info=dict(key=k,url=url,status='',sha='',count='',collections='',error='')
    try:
        r=requests.get(url,timeout=40)
        info.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        data=r.json()
        if k!='hubble':assert data['status']=='COMPLETE',data.get('msg','')
        rows=data['data']
        info.update(count=len(rows),collections=str(Counter(t.get('obs_collection','HSC') for t in rows)))
        keep=[{i:t.get(i) for i in ['obs_collection','obs_id','instrument_name','s_ra','s_dec','proposal_id']} for t in rows if t.get('obs_collection') in ('ROMAN','HST','JWST','Roman')]
        if keep:save('mast-'+k+'.csv',keep[:100])
    except Exception as e:info['error']=str(e)[:110]
    print(k,info['status'],info['collections'],info['error'],flush=True)
    return info
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('mast.csv',list(pool.map(get,search())))
