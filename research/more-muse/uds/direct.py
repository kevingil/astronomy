from gather import *
from inventory import requests,io,WCS,fits,hashlib,np
from image import get
from scipy.ndimage import map_coordinates,gaussian_filter
import matplotlib.pyplot as plt
def fetch(band):
    name='jw01837-o001_t001_nircam_clear-'+band+'_i2d.fits'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    hdr=get(url,0,172800)
    f=io.BytesIO(hdr)
    fits.Header.fromfile(f)
    h=fits.Header.fromfile(f)
    assert h['BITPIX']==-32 and h['EXTNAME']=='SCI'
    w=WCS(h).celestial
    width=h['NAXIS1']
    x,y=np.rint(w.all_world2pix(inventory.a,inventory.b,0)).astype(int)
    r=int(15/(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600))
    assert min(x,y,width-x,h['NAXIS2']-y)>r
    out=[]
    data=[]
    for n,k in enumerate(range(y-r,y+r,220)):
        start=f.tell()+4*k*width
        size=4*width*min(y+r-k,220)
        for i in range(3):
            try:
                raw=get(url,start,size)
                break
            except Exception:
                if i==2:raise
        out.append(dict(name=name,url=url,header=hashlib.sha256(hdr).hexdigest(),start=start,n=size,sha=hashlib.sha256(raw).hexdigest()))
        data.append(np.frombuffer(raw,dtype='>f4').reshape(-1,width)[:,x-r:x+r].copy())
        print(band,n,size,flush=True)
    np.savez(folder/(band+'.npz'),x=x-r,y=y-r,m=np.concatenate(data),h=h.tostring())
    return out
def plot():
    t=read('trials.csv')
    cat=read('catalog.csv')
    bands=['f115w','f200w','f356w']
    fig,ax=plt.subplots(2,2,figsize=(9,9))
    for axis,ids in zip(ax.ravel(),[[1,2],[3,5,14],[0],[6]]):
        a,b=np.mean([[float(t[i][k]) for k in ['ra','dec']] for i in ids],axis=0)
        scale=3600*np.cos(np.deg2rad(b))
        y,x=np.mgrid[-2.7:2.701:.02,-2.7:2.701:.02]
        colors=[]
        for band in bands:
            d=np.load(folder/(band+'.npz'))
            w=WCS(fits.Header.fromstring(d['h'].item())).celestial
            px,py=w.all_world2pix(a-x/scale,b+y/3600,0)
            im=map_coordinates(gaussian_filter(d['m'],.75),[py-float(d['y']),px-float(d['x'])],order=1)
            colors.append(np.clip(np.arcsinh((im-np.nanmedian(im))/.015)/5.5,0,1))
        axis.imshow(np.stack(colors[::-1],axis=-1),extent=(-2.7,2.7,-2.7,2.7),origin='lower')
        for i in ids:
            u,v=(a-float(t[i]['ra']))*scale,(float(t[i]['dec'])-b)*3600
            axis.add_patch(plt.Circle((u,v),.31,fill=False,lw=1.4,color='orange'))
            axis.text(u+(.22 if i==3 else 0),v+(-.56 if i==3 else .4),str(i),ha='center',color='orange')
        for r in cat:
            u,v=(a-float(r['ra']))*scale,(float(r['dec'])-b)*3600
            if max(abs(u),abs(v))<2.65:axis.plot(u,v,'+',color='cyan',ms=5)
    fig.supxlabel('West (arcsec)')
    fig.supylabel('North (arcsec)')
    fig.tight_layout()
    fig.savefig('direct.png',dpi=116)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        save('images.csv',[t for rows in pool.map(fetch,['f115w','f200w','f356w']) for t in rows])
    plot()
