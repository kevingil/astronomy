from single import *
from image import get
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
def load(t,start=0,n=86400):
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri='+t['dataURI']
    p=dest/(t['productFilename']+f'-{start}-{n}')
    for i in range(3):
        try:
            if not p.exists():p.write_bytes(get(url,start,n))
            raw=p.read_bytes()
            assert len(raw)==n
            return raw,dict(name=t['productFilename'],url=url,start=start,n=n,sha=hashlib.sha256(raw).hexdigest())
        except Exception as err:
            if i==2:raise
            time.sleep(4)
def sample(t):
    raw,row=load(t)
    stream=gs.io.BytesIO(raw)
    p=fits.Header.fromfile(stream)
    h=fits.Header.fromfile(stream)
    w=WCS(h,naxis=2)
    if w.has_celestial:u,v=w.all_world2pix(ra,dec,0)
    else:u,v=np.nan,np.nan
    row.update(ra=h.get('RA_REF'),dec=h.get('DEC_REF'),angle=h.get('ROLL_REF'),px=float(u),py=float(v),header=stream.tell())
    print(row['name'],row['ra'],row['dec'],u,v,flush=True)
    return row
if __name__=='__main__':
    jobs=[t for t in read('grism.csv') if '_00001_' in t['productFilename'] and t['productFilename'].endswith('_bsub.fits')]
    with gs.ThreadPoolExecutor(3) as pool:save('footprint.csv',list(pool.map(sample,jobs)))
    with gs.ThreadPoolExecutor(2) as pool:save('headers.csv',list(pool.map(lambda t:load(t)[1],[next(t for t in read('grism.csv') if t['productFilename'].endswith(s)) for s in ['nrcalong_cal.fits','nrcalong_x1d.fits']])))
