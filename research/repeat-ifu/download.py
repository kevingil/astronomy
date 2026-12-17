"""Download SCI arrays only. Preserve the original FITS header and data hashes."""
from inventory import *
import numpy as np,io,time
from astropy.io import fits
from astropy.wcs import WCS
from concurrent.futures import ThreadPoolExecutor
targets=['JADES_159717','MS1358-ARC','JADES_10013704','LAP1','J0224-4711',
 'SPT0346-52-IFU-OFFSET','SPT0346-52-IFU','Z6.1-6.2','VDESJ0020-3653',
 'TGSSJ1530+1049','J0217-0208','GNZ11','SGAS1110-IFU-POS1','SGAS1110-IFU-POS2',
 'DC-417567','DC-519281','DC-683613','SXDF-NB1006-2','DLA0817g','GRB-050820A']
def pick():
    allrows=read('pairs.csv')
    return [next(t for t in allrows if t['target']==name) for name in targets]

def get(url,start,n):
    for i in range(3):
        try:
            with requests.get(url,headers={'Range':f'bytes={start}-{start+n-1}'},stream=True,timeout=60) as r:
                r.raise_for_status()
                assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{start+n-1}/'),r.status_code
                data=r.content
                assert len(data)==n
                return data
        except Exception:
            if i==2:raise
            time.sleep(2)

def fetch(job):
    idx,t,phase=job
    name=t[phase]+'_s3d.fits'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    path=cache/(name+'.npz')
    rec=dict(idx=idx,field=t['target'],phase=phase,url=url,start='',size='',provenance='',date='',width='',height='',planes='',hdr_sha='',sci_sha='',error='')
    if path.exists() and path.with_suffix('.json').exists():
        return json.loads(path.with_suffix('.json').read_text())
    try:
        buf=get(url,0,172800)
        f=io.BytesIO(buf)
        prim=fits.Header.fromfile(f)
        h=fits.Header.fromfile(f)
        assert h['BITPIX']==-32 and h['EXTNAME']=='SCI'
        shape=tuple(h[f'NAXIS{i}'] for i in (3,2,1))
        start=f.tell()
        n=int(np.prod(shape))*4
        assert n<200000000
        data=get(url,start,n)
        rec.update(start=start,size=n,date=prim.get('DATE-BEG',''),provenance=prim.get('ASN_TAB',''),
            width=shape[2],height=shape[1],planes=shape[0],hdr_sha=hashlib.sha256(buf[:start]).hexdigest(),
            sci_sha=hashlib.sha256(data).hexdigest())
        np.savez(path,h=h.tostring(),p=prim.tostring(),data=np.frombuffer(data,dtype='>f4').reshape(shape))
        path.with_suffix('.json').write_text(json.dumps(rec))
        print(idx,phase,name,shape,rec['date'],flush=True)
    except Exception as e:
        rec['error']=repr(e)[:230]
        print(idx,name,rec['error'],flush=True)
    return rec

if __name__=='__main__':
    selected=pick()
    save('selected.csv',selected)
    with ThreadPoolExecutor(3) as pool:
        for phase in ['early','late']:
            rows=list(pool.map(fetch,[(i,t,phase) for i,t in enumerate(selected)]))
            save(phase+'.csv',rows)
