from gather import *
from image import get
def getimage(t):
    name=t['obs_id']+'_i2d.fits'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    hdr=get(url,0,172800)
    f=io.BytesIO(hdr)
    fits.Header.fromfile(f)
    h=fits.Header.fromfile(f)
    assert h['BITPIX']==-32 and h['EXTNAME']=='SCI'
    w=WCS(h).celestial
    x,y=np.rint(w.all_world2pix(gs.a,gs.b,0)).astype(int)
    width=h['NAXIS1']
    radius=min(int(19/(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600)),x,y,width-x,h['NAXIS2']-y)
    assert radius>0
    start=f.tell()+4*(y-radius)*width
    n=2*radius*width*4
    raw=get(url,start,n)
    m=np.frombuffer(raw,dtype='>f4').reshape(2*radius,width)[:,x-radius:x+radius]
    np.savez(dest/(name+'.npz'),x=x-radius,y=y-radius,m=m,h=h.tostring())
    return dict(name=name,url=url,header=hashlib.sha256(hdr).hexdigest(),start=start,n=n,sha=hashlib.sha256(raw).hexdigest(),valid=np.isfinite(m).mean())
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        save('webb-images.csv',list(pool.map(getimage,[r for r in read('images.csv') if r['instrument_name']=='NIRCAM/IMAGE'])))
