from gather import *
from inventory import np,WCS,fits
from astropy.table import Table
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
def camera(band):
    d=np.load(next(dest.glob(f'*{band}*fits.npz')))
    w=WCS(fits.Header.fromstring(d['h'].item())).celestial
    return d['m'],w,float(d['x']),float(d['y'])
def catalog():
    rows=read("webb-cat.csv")
    for name in sorted(dest.glob('hst_*cat.ecsv')):
        tab=Table.read(name,format='ascii.ecsv')
        c=SkyCoord(np.asarray(tab['RA']),np.asarray(tab['DEC']),unit='deg')
        dist=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
        rows.extend(dict(product=name.name,label=tab['ID'][i],ra=c.ra.deg[i],dec=c.dec.deg[i],sep=dist[i]) for i in np.where(dist<30)[0])
    save('catalog.csv',rows)
    print(len(rows))
def show():
    m,w,x0,y0=camera('f814w')
    p=read('catalog.csv')
    fig,ax=plt.subplots(figsize=(6,6))
    ax.imshow(np.arcsinh((gaussian_filter(m,1.1)-gaussian_filter(m,16))/.0015),vmin=-1.2,vmax=3.4,cmap='gray',origin='lower')
    x,y=w.all_world2pix([[float(t['ra']),float(t['dec'])] for t in p if 'total' in t['product']],0).T
    ax.plot(x-x0,y-y0,'+',ms=4,alpha=.55,color='#02e6fa')
    ax.set(xlim=(0,m.shape[1]),ylim=(0,m.shape[0]),title='HST F814W with catalog positions')
    fig.tight_layout()
    fig.savefig('field.png',dpi=108)
if __name__=='__main__':
    catalog()
    show()
def register(j):
    from scipy.ndimage import map_coordinates
    from scipy.stats import median_abs_deviation as mad
    d=np.load(dest/f'{j}-7050.npz')
    m=np.nanmedian(d['flux'][::3],axis=0)
    w0=WCS(fits.Header.fromstring(d['h'].item()))
    im,w,x0,y0=camera('f814w')
    yy,xx=np.indices(m.shape)
    a,b=w0.all_pix2world(xx,yy,0)
    u,v=w.all_world2pix(a,b,0)
    template=map_coordinates(gaussian_filter(im,3.5),[v-y0,u-x0],order=1)
    def normalize(image):
        smooth=gaussian_filter(image,.9)
        z=smooth-gaussian_filter(smooth,5)
        return np.clip(z/mad(z.ravel(),scale='normal'),-4,9)
    t=normalize(template)
    z=normalize(np.nan_to_num(m,nan=np.nanmedian(m)))
    size=12
    inner=np.s_[size:-size,size:-size]
    def score(dx,dy):
        shifted=map_coordinates(t,[yy[inner]+dy,xx[inner]+dx],order=1)
        return np.corrcoef(z[inner].ravel(),shifted.ravel())[0,1]
    from scipy.optimize import minimize
    values=np.array([[score(i,l) for i in range(-size,size+1)] for l in range(-size,size+1)])
    iy,ix=np.unravel_index(np.argmax(values),values.shape)
    opt=minimize(lambda x:-score(*x),[ix-size,iy-size],bounds=[(-size,size)]*2)
    print(j,opt.x,-opt.fun,np.median(values),flush=True)
    return dict(j=j,dx=opt.x[0],dy=opt.x[1],correlation=-opt.fun,median=np.median(values))
