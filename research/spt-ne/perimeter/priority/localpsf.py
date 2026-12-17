from survey import *
import numpy as np
from astropy.io import fits
info=read('../../../deblend/peak89/psf-data.csv')[0]
def get(start,n):
    with requests.get(info['url'],headers={'Range':f'bytes={start}-{start+n-1}'},stream=True,timeout=62) as r:
        assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{start+n-1}/')
        assert len(r.content)==n
        return r.content
def retrieve():
    p=8640+(4*5313**2+2879)//2880*2880
    h=fits.Header.fromstring(get(p,5760))
    raw=get(p+len(h.tostring()),h['NAXIS1']*h['NAXIS2'])
    assert hashlib.sha256(raw).hexdigest()==info['sha']
    d=np.frombuffer(raw,dtype='>f8').reshape(-1,7)
    dist=np.hypot((d[:,4]-ra)*2394,(d[:,5]-dec)*3600)
    indexes=np.argsort(dist)[:4]
    rows=[]
    cachepsf={}
    for n in indexes:
        cx,cy,x,y,u,v,fwhm=d[n]
        ox=int(cx)-11
        start=8640+(int(cy)-11)*5313*4
        if start not in cachepsf:cachepsf[start]=get(start,21*5313*4)
        patch=cachepsf[start]
        psf=np.frombuffer(patch,dtype='>f4').reshape(-1,5313)[:,ox:ox+21]
        assert np.unravel_index(psf.argmax(),psf.shape)==(10,10)
        np.save(cache/f'242-psf-{n}.npy',psf)
        rows.append(dict(index=n,ra=u,dec=v,sep=sep(u,v),fwhm=fwhm,start=start,sha=hashlib.sha256(patch).hexdigest(),stamp=hashlib.sha256(psf.tobytes()).hexdigest()))
        print(n,dist[n],fwhm,flush=True)
    save('localpsf.csv',rows)
if __name__=='__main__':retrieve()
