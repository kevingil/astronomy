"""Extract in-memory Gemini GMOS stacked imaging near the SPT western pair."""
from survey import *
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from pathlib import Path
def get(t):
    name=t['name']
    url='https://archive.gemini.edu/file/'+name
    meta=dict(name=name,url=url,md5=t['data_md5'],band=t['filter_name'],status='',sha='',hdu='',x='',y='',scale='',cut='',error='')
    try:
        r=requests.get(url,timeout=105)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        print(name,len(r.content),meta['md5'],hashlib.md5(r.content).hexdigest(),flush=True)
        assert hashlib.md5(r.content).hexdigest()==meta['md5']
        with fits.open(io.BytesIO(r.content)) as hd:
            print([(h.name,getattr(h,'shape','')) for h in hd[:12]],flush=True)
            i=next(i for i,h in enumerate(hd) if h.name=='SCI')
            w=WCS(hd[i].header).celestial
            x,y=np.rint(w.all_world2pix(ra,dec,0)).astype(int)
            m=hd[i].data
            print(x,y,w.pixel_scale_matrix*3600,flush=True)
            assert min(x,y,m.shape[1]-x,m.shape[0]-y)>40
            u=max(0,x-300)
            v=max(0,y-300)
            d=m[v:y+301,u:x+301].astype('f')
            assert np.isfinite(d).mean()>.8
            w.wcs.crpix-=[u,v]
            meta.update(hdu=i,x=u,y=v,scale=np.linalg.norm(w.pixel_scale_matrix[0])*3600,cut=hashlib.sha256(d.tobytes()).hexdigest())
            np.savez_compressed(cache/('242-'+name+'.npz'),d=d,h=w.to_header().tostring())
    except Exception as e:meta['error']=str(e)[:155] or 'invalid data'
    print(name,meta['status'],meta['error'],flush=True)
    return meta
if __name__=='__main__':
    inputs=[t for t in read('img-gemini.csv') if t['name'].endswith('reducedStack.fits')]
    out=[]
    for t in inputs:
        out.append(get(t))
        save('gmos.csv',out)
