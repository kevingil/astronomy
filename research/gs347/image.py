"""Sample the actual Webb images near GS347 trial 1 by HTTP byte ranges."""
from cubes import *
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates,gaussian_filter
def get(url,start,n):
    r=requests.get(url,headers={'Range':f'bytes={start}-{start+n-1}'},timeout=70,stream=True)
    with r:
        assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {start}-{start+n-1}/'),r.status_code
        assert len(r.content)==n
        return r.content

def cut(f):
    name='jw01210-o001_t002_nircam_clear-'+f+'_i2d.fits'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    hdr=get(url,0,172800)
    stream=io.BytesIO(hdr)
    fits.Header.fromfile(stream)
    h=fits.Header.fromfile(stream)
    offset=stream.tell()
    w=WCS(h).celestial
    assert h['BITPIX']==-32 and h['EXTNAME']=='SCI'
    l,i=np.round(w.all_world2pix(53.07786,-27.86384,0)).astype(int)
    width=h['NAXIS1']
    assert i>=90 and l>=90 and i+90<h['NAXIS2'] and l+90<width
    start=offset+4*(i-90)*width
    n=180*width*4
    raw=get(url,start,n)
    m=np.frombuffer(raw,dtype='>f4').reshape(180,width)[:,l-90:l+90]
    y,x=np.mgrid[-2:2.01:.01,-2:2.01:.01]
    u,v=w.all_world2pix(53.07786-x/3182,-27.86384+y/3600,0)
    d=map_coordinates(gaussian_filter(m,.8),[v-i+90,u-l+90],order=1)
    row=dict(name=name,url=url,header=hashlib.sha256(hdr).hexdigest(),start=start,n=n,sha=hashlib.sha256(raw).hexdigest(),valid=np.isfinite(d).mean())
    return d,row

if __name__=='__main__':
    fig,axes=plt.subplots(1,3,figsize=(10,3.5))
    bands=['f115w','f150w','f200w']
    with ThreadPoolExecutor(2) as pool:
        data=list(pool.map(cut,bands))
    save('image-inputs.csv',[r for d,r in data])
    coords=[r for r in read('catalog.csv') if ((float(r['ra'])-53.07786)*3182)**2+((float(r['dec'])+27.86384)*3600)**2<4]
    for ax,k,(d,r) in zip(axes,bands,data):
        ax.imshow(np.arcsinh((d-np.nanmedian(d))/.015),extent=(-2,2,-2,2),origin='lower',cmap='gray',vmin=-.8,vmax=np.nanpercentile(np.arcsinh((d-np.nanmedian(d))/.015),99.99)+.15)
        ax.set_title(k.upper())
        for t in coords:
            ax.plot((53.07786-float(t['ra']))*3182,(float(t['dec'])+27.86384)*3600,'+',color='cyan',ms=5)
        ax.add_patch(plt.Circle((0,0),.15,fill=False,color='#fa6e36',lw=1.6))
    fig.tight_layout()
    fig.savefig('trial1.png',dpi=120)
