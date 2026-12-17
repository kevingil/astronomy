from lookup import *
import time
def get(url,start,n):
    res=requests.get(url,headers={"Range":f"bytes={start}-{start+n-1}"},timeout=90,stream=True)
    with res:
        assert res.status_code==206 and res.headers["Content-Range"].startswith(f"bytes {start}-{start+n-1}/")
        return res.content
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
    jobs=[t for t in read('grism.csv') if t['productFilename'].endswith('_bsub.fits')]
    with gs.ThreadPoolExecutor(3) as pool:save('footprint.csv',list(pool.map(sample,jobs)))
