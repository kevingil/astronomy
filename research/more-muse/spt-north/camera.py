from gather import *
import hubble,webb_image
from astropy.table import Table
from astropy.coordinates import SkyCoord
def imaging():
    jobs={t['productFilename']:t for t in read('../south/products.csv') if 'total' not in t['productFilename'] and t['productFilename'].endswith(('_jcvga4_drc.fits','_icvg04_drz.fits'))}
    with ThreadPoolExecutor(2) as pool:
        save('hubble.csv',list(pool.map(hubble.fetch,jobs.values())))
        save('webb-images.csv',list(pool.map(webb_image.getimage,[r for r in read('images.csv') if r['instrument_name']=='NIRCAM/IMAGE'])))
def catalogs():
    source=cache.parent/'spt0421s'
    rows=[]
    for m in ['webb','hubble']:
        for r in read('../south/'+m+'.csv'):
            name=r['name']
            if not name.endswith('.ecsv'):continue
            path=source/name
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
            tab=Table.read(path,format='ascii.ecsv')
            if m=='webb':c,labels=tab['sky_centroid'],tab['label']
            else:c,labels=SkyCoord(np.asarray(tab['RA']),np.asarray(tab['DEC']),unit='deg'),tab['ID']
            d=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
            rows.extend(dict(product=name,label=labels[i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=d[i]) for i in np.where(d<30)[0])
    save('catalog.csv',rows)
if __name__=='__main__':
    imaging()
    catalogs()
