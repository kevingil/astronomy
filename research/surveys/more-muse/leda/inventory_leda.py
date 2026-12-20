"""Resolve Hubble visits and MUSE exposure membership."""
import sys,json,hashlib
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make
gs.a,gs.b=54.888037,-31.792548
dest=cache.parent/'leda'
dest.mkdir(exist_ok=True)
def hst():
    q=dict(service='Mast.Caom.Products',params=dict(obsid='118317236,118317234,118317238'),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(q))
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    out=r.json()
    assert out['status']=='COMPLETE',r.text[:130]
    save('hst-query.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),total=len(out['data']))])
    products=[{k:v[k] for k in ['productFilename','description','size','dataURI']} for v in out['data'] if v['productFilename'].endswith(('.fits','.ecsv'))]
    save('products.csv',products)
if __name__=='__main__':
    jobs=sorted([t for t in read('../eso.csv') if t['target_name']=='LEDA 74840' and t['obs_id'].isdigit()],key=lambda t:t['t_min'])
    with ThreadPoolExecutor(3) as pool:
        task=pool.submit(hst)
        out=list(pool.map(probe,jobs))
        ids=[f for t in out for f in t['raw'].split()]
        assert len(set(ids))==len(ids)
        save('muse.csv',out)
        task.result()
