from gather import *
import hubble
from astropy.coordinates import SkyCoord
from astropy.table import Table
from single import ra,dec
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
if __name__=='__main__':retrieve()
