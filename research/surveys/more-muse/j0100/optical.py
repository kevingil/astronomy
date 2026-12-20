from gather import *
import hubble
from astropy.coordinates import SkyCoord
from astropy.table import Table
from single import ra,dec
def retrieve():
    data=[r for r in read("../images.csv") if r["target"]=="J0100-15157-16221"]
    ids=','.join(str(t['obsid']) for t in data if t['obs_id'].startswith(('hst_13645','hst_15085')))
    q=dict(service='Mast.Caom.Products',params=dict(obsid=ids),format='json',pagesize=5000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(q))
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    out=r.json()
    assert out['status']=='COMPLETE',r.text[:130]
    save('hst-query.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),total=len(out['data']))])
    products=[{k:v[k] for k in ['productFilename','description','size','dataURI']} for v in out['data'] if v['productFilename'].endswith(('.fits','.ecsv'))]
    save('products.csv',products)
if __name__=='__main__':
    if not Path('products.csv').exists():retrieve()
    jobs={r['productFilename']:r for r in read('products.csv') if r['productFilename'].endswith('.ecsv') or ('total' not in r['productFilename'] and r['productFilename'].endswith(('_jdll04_drc.fits','_jcnn01_drc.fits','_jcnn02_drc.fits')))}
    with ThreadPoolExecutor(2) as pool:rows=list(pool.map(hubble.fetch,jobs.values()))
    save('hubble.csv',rows)
    out=[]
    for t in rows:
        if t['error'] or not t['name'].endswith('.ecsv'):continue
        tab=Table.read(dest/t['name'],format='ascii.ecsv')
        c=SkyCoord(np.asarray(tab['RA']),np.asarray(tab['DEC']),unit='deg')
        d=c.separation(SkyCoord(ra,dec,unit='deg')).arcsec
        for i in np.where(d<4)[0]:
            out.append(dict(product=t['name'],label=tab['ID'][i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=d[i]))
    if out:save('optical.csv',sorted(out,key=lambda t:t['sep']))
