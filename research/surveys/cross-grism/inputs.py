"""Check the orientation, visit, and detector coverage in public FITS headers."""
from inventory import *
import io,time,warnings
from astropy.io import fits
from astropy.wcs import WCS
from concurrent.futures import ThreadPoolExecutor
warnings.filterwarnings('ignore',module='astropy.wcs')
def part(t,start,n,keep=True):
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri='+t['dataURI']
    name=t['productFilename']
    p=cache/f'{name}-{start}-{n}'
    for i in range(3):
        try:
            if p.exists():raw=p.read_bytes()
            else:
                with requests.get(url,headers={'Range':f'bytes={start}-{start+n-1}'},stream=True,timeout=90) as r:
                    assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{start+n-1}/'),r.status_code
                    raw=r.content
                assert len(raw)==n
                if keep:p.write_bytes(raw)
            assert len(raw)==n
            return raw,dict(name=name,url=url,start=start,n=n,sha=hashlib.sha256(raw).hexdigest())
        except Exception:
            if i==2:raise
            time.sleep(5)
def header(t):
    raw,r=part(t,0,86400)
    stream=io.BytesIO(raw)
    p=fits.Header.fromfile(stream)
    h=fits.Header.fromfile(stream)
    assert h['BITPIX']==-32 and h['NAXIS1']==h['NAXIS2']==2048
    w=WCS(h)
    ra,dec=map(float,(pair['ra'],pair['dec']))
    x,y=w.all_world2pix(ra,dec,0)
    a,b=w.all_pix2world(1023.5,1023.5,0)
    r.update(obsid=t['obsid'],visit=p['VISIT_ID'],day=p['DATE-OBS'],start_mjd=p['EXPSTART'],end_mjd=p['EXPEND'],
             module=p['MODULE'],grism=p['PUPIL'],band=p['FILTER'],ref=p['R_SPCWCS'],duration=p['EFFEXPTM'],px=float(x),py=float(y),
             center_ra=float(a),center_dec=float(b),offset=stream.tell())
    return r
if __name__=='__main__':
    for name in sys.argv[1:]:
        pair=next(r for r in read('pairs.csv') if r['target']==name)
        jobs=[r for r in read(name+'-products.csv') if r['productFilename'].endswith('_bsub.fits')]
        print(name,len(jobs),len(set(r['productFilename'] for r in jobs)),flush=True)
        with ThreadPoolExecutor(3) as pool:rows=list(pool.map(header,jobs))
        ori={r[k]: 'GRISM'+k.upper() for r in read('pairs.csv') if r['target']==name for k in ['r','c']}
        assert all(t['grism']==ori[t['obsid']] for t in rows)
        save(name+'-inputs.csv',rows)
