"""Use the independent Webb and Hubble source lists for positional checks."""
from gather import *
sys.path.insert(0,'../south')
import webb_image,hubble
from astropy.table import Table
from astropy.coordinates import SkyCoord
def jobs():
    for r in read('mast.csv'):
        obs=r['obs_id']
        if r['instrument_name']=='NIRCAM/IMAGE':
            yield 'JWST',obs+'_cat.ecsv'
        if obs.startswith(('hst_14252','hst_14677')) and 'total' not in obs:
            for kind in ['point','segment']:yield 'HST',obs+'_'+kind+'-cat.ecsv'
def fetch(job):
    group,name=job
    rec=hubble.fetch(dict(productFilename=name,dataURI='mast:'+group+'/product/'+name))
    return rec
def compile_lists():
    rows=[]
    for r in read('cameras.csv'):
        if r['error']:continue
        name=r['name']
        path=dest/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
        tab=Table.read(path,format='ascii.ecsv')
        if name.startswith('jw'):c,labels=tab['sky_centroid'],tab['label']
        else:c,labels=SkyCoord(np.asarray(tab['RA']),np.asarray(tab['DEC']),unit='deg'),tab['ID']
        d=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
        rows.extend(dict(product=name,label=labels[i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=d[i]) for i in np.where(d<30)[0])
    save('space.csv',rows)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        save('cameras.csv',list(pool.map(fetch,jobs())))
        compile_lists()
        save('webb-images.csv',list(pool.map(webb_image.getimage,[r for r in read('mast.csv') if r['instrument_name']=='NIRCAM/IMAGE'])))
