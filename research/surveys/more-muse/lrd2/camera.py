from prepare import *
from astropy.table import Table
from astropy.coordinates import SkyCoord
def image(t):
    name=t['obs_id']+'_i2d.fits'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    def get(start,n):
        with requests.get(url,headers={'Range':f'bytes={start}-{start+n-1}'},timeout=100,stream=True) as r:
            assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{start+n-1}/')
            assert len(r.content)==n
            return r.content
    hdr=get(0,172800)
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
    raw=get(start,n)
    m=np.frombuffer(raw,dtype='>f4').reshape(2*radius,width)[:,x-radius:x+radius]
    np.savez(dest/(name+'.npz'),x=x-radius,y=y-radius,m=m,h=h.tostring())
    print(name,m.shape,np.isfinite(m).mean(),flush=True)
    return dict(name=name,url=url,header=hashlib.sha256(hdr).hexdigest(),start=start,n=n,sha=hashlib.sha256(raw).hexdigest(),valid=np.isfinite(m).mean())
def cat(t):
    name=t['obs_id']+'_cat.ecsv'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    r=requests.get(url,timeout=110)
    r.raise_for_status()
    d=Table.read(io.BytesIO(r.content),format='ascii.ecsv')
    c=d['sky_centroid']
    dist=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
    rows=[dict(product=name,label=d['label'][i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=dist[i]) for i in np.where(dist<30)[0]]
    return dict(name=name,url=url,sha=hashlib.sha256(r.content).hexdigest(),n=len(rows)),rows
if __name__=='__main__':
    ts=read('images.csv')
    with ThreadPoolExecutor(2) as p:
        out=list(p.map(cat,ts))
        save('catalog-inputs.csv',[r for r,_ in out])
        save('catalog.csv',[v for _,s in out for v in s])
        save('webb-images.csv',list(p.map(image,ts[:2])))
