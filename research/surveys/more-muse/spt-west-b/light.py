from gather import *
sys.path.insert(0,'../south')
import webb_image
from astropy.table import Table
from astropy.coordinates import SkyCoord
def catalog():
    source=cache.parent/'spt-west'
    rows=[]
    for r in read('../spt-west/cameras.csv'):
        name=r['name']
        if r['error']:continue
        assert any(name.startswith(t['obs_id']+'_') for t in read('mast.csv'))
        path=source/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
        tab=Table.read(path,format='ascii.ecsv')
        if name.startswith('jw'):c,labels=tab['sky_centroid'],tab['label']
        else:c,labels=SkyCoord(np.asarray(tab['RA']),np.asarray(tab['DEC']),unit='deg'),tab['ID']
        d=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
        rows.extend(dict(product=name,label=labels[i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=d[i]) for i in np.where(d<30)[0])
    save('space.csv',rows)
if __name__=='__main__':
    catalog()
    if 'images' in sys.argv:
        with ThreadPoolExecutor(2) as p:save('webb-images.csv',list(p.map(webb_image.getimage,[r for r in read('mast.csv') if r['instrument_name']=='NIRCAM/IMAGE'])))
