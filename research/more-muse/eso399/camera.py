from gather import *
from astropy.table import Table
from astropy.coordinates import SkyCoord
sys.path.append('../south')
import hubble
def jobs():
    for name in ["hst_15444_d6_acs_wfc_f814w_jdrwd6"]:
        for suf in ['_drc.fits','_point-cat.ecsv','_segment-cat.ecsv']:
            f=name+suf
            yield dict(productFilename=f,dataURI='mast:HST/product/'+f)
def catalogs():
    rows=[]
    for r in read('hubble.csv'):
        if r['error'] or not r['name'].endswith('.ecsv'):continue
        path=dest/r['name']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
        d=Table.read(path,format='ascii.ecsv')
        c=SkyCoord(np.asarray(d['RA']),np.asarray(d['DEC']),unit='deg')
        sep=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
        rows.extend(dict(product=r['name'],label=d['ID'][i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=sep[i]) for i in np.where(sep<42)[0])
    if rows:save('catalog.csv',rows)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('hubble.csv',list(p.map(hubble.fetch,jobs())))
    catalogs()
