"""Check HST and Webb coverage in the southern SPT0421 pointing."""
from pathlib import Path
import sys
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
import json,hashlib
gs.a,gs.b=65.318946,-48.769902
dest=cache.parent/'spt0421s'
dest.mkdir(exist_ok=True)
def imaging():
    key=f"{gs.a}, {gs.b}, 0.001"
    path=cache.parent/'more-muse'/(hashlib.sha256(key.encode()).hexdigest()[:18]+'.json')
    data=json.loads(path.read_bytes())['data']
    save('images.csv',data)
    ids=','.join(str(t['obsid']) for t in data if t['obs_id'].startswith('hst_14252'))
    q=dict(service='Mast.Caom.Products',params=dict(obsid=ids),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(q))
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    out=r.json()
    assert out['status']=='COMPLETE',r.text[:130]
    save('hst-query.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),total=len(out['data']))])
    products=[{k:v[k] for k in ['productFilename','description','size','dataURI']} for v in out['data'] if v['productFilename'].endswith(('.fits','.ecsv'))]
    save('products.csv',products)
def spectra():
    jobs=sorted([t for t in read('../eso.csv') if t['target_name']=='SPT0421_S' and t['obs_id'].isdigit()],key=lambda t:t['t_min'])
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(probe,jobs))
    ids=[f for t in out for f in t['raw'].split()]
    assert len(set(ids))==len(ids)
    save('muse.csv',out)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:
        a=p.submit(imaging)
        spectra()
        a.result()
