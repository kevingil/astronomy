import sys
sys.path.insert(0,'../../more-muse')
from survey import *
from inventory import requests,make,np,WCS,io,fits
import json,hashlib
ra,dec=36.10992,-47.19147
dest=cache.parent/'j0224-grism'
dest.mkdir(exist_ok=True)
def mast():
    key=f'{ra}, {dec}, 0.0004'
    req=dict(service='Mast.Caom.Cone',params=dict(ra=float(ra),dec=float(dec),radius=.0004),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    data=r.json()
    assert data['status']=='COMPLETE'
    save('point-query.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),n=len(data['data']))])
    rows=[{k:t[k] for k in ['obsid','obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']} for t in data['data'] if t['obs_collection'] in ('JWST','HST')]
    if rows:save('point.csv',rows)
def retrieve():
    ids=next(r['obsid'] for r in read('point.csv') if r['instrument_name']=='NIRCAM/GRISM' and r['dataRights']=='PUBLIC')
    q=dict(service='Mast.Caom.Products',params=dict(obsid=ids),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(q))
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    out=r.json()
    assert out['status']=='COMPLETE',r.text[:130]
    save('grism-query.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),total=len(out['data']))])
    products=[{k:v[k] for k in ['productFilename','description','size','dataURI']} for v in out['data'] if v['productFilename'].endswith(('.fits','.ecsv','.json'))]
    save('grism.csv',products)
if __name__=='__main__':
    if not Path('point.csv').exists():mast()
    retrieve()
