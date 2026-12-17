from locate import *
from scipy.ndimage import map_coordinates
from scipy.optimize import minimize
from scipy.stats import median_abs_deviation as mad
from scipy.signal import correlate
import matplotlib.pyplot as plt
f=np.load(next(dest.glob('hst*.npz')))
h=WCS(fits.Header.fromstring(f['h'].item())).celestial
scale=3600*np.sqrt(abs(np.linalg.det(h.pixel_scale_matrix)))
def hst(x,y,s):
    u,v=h.all_world2pix(*sky(x,y),0)
    return map_coordinates(gaussian_filter(f['m'],s/scale),[v-float(f['y']),u-float(f['x'])],order=1,cval=np.nan)
def normalized(m):
    m=np.nan_to_num(m,nan=np.nanmedian(m))
    z=gaussian_filter(m,.8)-gaussian_filter(m,7)
    return np.clip(z/mad(z.ravel(),scale='normal'),-4,14)
def register(j):
    g=np.load(dest/f'ref-{j}.npz')
    w=WCS(fits.Header.fromstring(g['h'].item()))
    m=g['m']
    y,x=np.indices(m.shape)
    p,q=rel(*w.all_pix2world(x,y,0))
    s=.02542 if j in narrow else .2
    # Extend reference grid for translation estimates near the edges.
    top=150 if j in narrow else 24
    u,v=np.meshgrid(np.arange(m.shape[1]+2*top)-top,np.arange(m.shape[0]+2*top)-top)
    a,b=rel(*w.all_pix2world(u,v,0))
    ref=hst(a,b,.04 if j in narrow else .31)
    r=normalized(ref)
    z=normalized(m)
    yy,xx=np.unravel_index(correlate(r,z,mode='valid').argmax(),(2*top+1,2*top+1))
    idx=np.s_[::2,::2]
    def score(p):
        a1,b1=p
        pix=[y[idx]+b1+top,x[idx]+a1+top]
        tmp=map_coordinates(r,pix,order=1)
        ok=map_coordinates(np.isfinite(ref).astype(float),pix,order=1)>.99
        return -np.corrcoef(tmp[ok],z[idx][ok])[0,1]
    init=[xx-top,yy-top]
    t=minimize(score,init,bounds=[(n-2,n+2) for n in init])
    offx,offy=t.x
    k,i=np.unravel_index(np.nanargmax(gaussian_filter(np.nan_to_num(m),1.5)),m.shape)
    a1,b1=rel(*w.all_pix2world(i+offx,k+offy,0))
    return dict(j=j,scale=s,dx=offx,dy=offy,corr=-t.fun,bright_x=a1,bright_y=b1)
def show():
    fig,axes=plt.subplots(2,3,figsize=(12,8),layout='constrained')
    for ax,r,j in zip(axes.flat,[18,18,18,3.6,3.6,3.6],[None,1,6,None,0,5]):
        y,x=np.mgrid[-r:r:340j,-r:r:340j]
        if j is None:
            m=hst(x,y,.035);name='HST F814W'
        else:
            t=read('registration.csv')[j]
            g=np.load(dest/f'ref-{j}.npz')
            w=WCS(fits.Header.fromstring(g['h'].item()))
            u,v=w.all_world2pix(*sky(x,y),0)
            m=map_coordinates(g['m'],[v-float(t['dy']),u-float(t['dx'])],order=1,cval=np.nan)
            name=f'MUSE {j}'
        z=(m-np.nanmedian(m))/mad(m.ravel(),nan_policy='omit',scale='normal')
        ax.imshow(np.arcsinh(z),origin='lower',extent=(-r,r,-r,r),cmap='gray',vmin=-1.6,vmax=5)
        ax.set_title(name)
        if ax in axes[:,0]:ax.set_ylabel('North (arcsec)')
        if r<5:ax.set_xlabel('West (arcsec)')
    fig.savefig('field.png',dpi=108)
if __name__=='__main__':
    save('registration.csv',[register(j) for j in range(11)])
    show()
