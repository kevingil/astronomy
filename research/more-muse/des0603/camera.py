from gather import *
from astropy.coordinates import SkyCoord
from astropy.table import Table
from hubble import fetch
sys.path.insert(0,"../spt-west")
from imaging import fetch as direct
def jobs():
    for name in ['hst_16773_c7_wfc3_uvis_f200lp_ienhc7','hst_16773_c7_wfc3_ir_f140w_ienhc7']:
        for suf in ['_drc.fits' if 'uvis' in name else '_drz.fits','_point-cat.ecsv','_segment-cat.ecsv']:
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
        rows.extend(dict(product=r['name'],label=d['ID'][i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=sep[i]) for i in np.where(sep<44)[0])
    if rows:save('catalog.csv',rows)
if __name__=='__main__':
    url=make('https://www.legacysurvey.org/viewer/fits-cutout',ra=gs.a,dec=gs.b,size=330,pixscale=.2,layer='ls-dr11',bands='griz')
    save('imaging.csv',[direct(('ls-dr11.fits',url))])
    with ThreadPoolExecutor(2) as p:save('hubble.csv',list(p.map(fetch,jobs())))
    catalogs()
