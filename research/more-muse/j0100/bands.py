"""Match local HST offsets to Webb and measure fixed-position aperture contrasts."""
from scene import *
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
scale=3600*np.cos(np.deg2rad(dec))
def coords(cam,x,y):
    d,w,x0,y0=cam
    u,v=w.all_world2pix(ra-x/scale,dec+y/3600,0)
    return [v-y0,u-x0]
def fromcam(cam,x,y,smooth):
    d=cam[0]
    return map_coordinates(gaussian_filter(d,smooth),coords(cam,x,y),order=1,cval=np.nan)
def norm(d):
    d=np.where(np.isfinite(d),d,np.nanmedian(d))
    a=d-gaussian_filter(d,5)
    return np.clip(a/mad(a.ravel(),scale='normal'),-3,10)
def register(cam):
    y,x=np.mgrid[-5:5.01:.05,-5:5.01:.05]
    t=norm(fromcam(camera('f115w'),x,y,1.6))
    m=norm(fromcam(cam,x,y,1))
    use=(np.hypot(x,y)>.6)&(np.maximum(abs(x),abs(y))<4.4)
    def cost(offset):
        a,b=offset
        v=map_coordinates(m,[100+(y[use]+b)/.05,100+(x[use]+a)/.05],order=1)
        return -np.corrcoef(t[use],v)[0,1]
    initial=min([(a,b) for a in np.arange(-.4,.401,.1) for b in np.arange(-.4,.401,.1)],key=cost)
    opt=minimize(cost,initial,bounds=[(-.5,.5)]*2)
    assert np.isfinite(opt.fun)
    return *opt.x,-opt.fun
def aperture(d,x,y,u,v):
    r=np.hypot(x-u,y-v)
    return np.mean(d[r<.11])-np.median(d[(r>.16)&(r<.25)])
if __name__=='__main__':
    fig,axes=plt.subplots(3,3,figsize=(9,9))
    rows=[]
    y,x=np.mgrid[-3:3.01:.02,-3:3.01:.02]
    for ax,path in zip(axes.ravel(),sorted(dest.glob('*fits.npz'))):
        name=path.name[:-9]
        cam=camera(name)
        if name.startswith('hst'):
            a,b,cc=register(cam)
            band=name.split('_')[5]+' '+name.split('_')[6]
        else:
            a,b,cc=0,0,''
            band=name.split('-')[-1].split('_')[0]
        d=fromcam(cam,x+a,y+b,0)
        med=np.median(d)
        noise=mad(d.ravel(),scale='normal')
        center=aperture(d,x,y,0,-.055)
        controls=[aperture(d,x,y,u,v) for u in np.arange(-2.4,2.41,.32) for v in np.arange(-2.4,2.41,.32) if np.hypot(u,v)>.36]
        scatter=mad(controls,scale='normal')
        score=(center-np.median(controls))/scatter
        rows.append(dict(name=name,west=a,north=b,cc=cc,aperture=center,scatter=scatter,contrast=score,higher=sum(t>=center for t in controls),controls=len(controls)))
        ax.imshow(np.arcsinh((gaussian_filter(d,1.5)-med)/noise),extent=(-3,3,-3,3),origin='lower',cmap='gray',vmin=-.85,vmax=2.9)
        ax.add_patch(plt.Circle((0,-.055),.15,color='#ffb637',fill=False))
        ax.set(xlim=(-1.35,1.35),ylim=(-1.35,1.35),title=band.upper())
    fig.supxlabel('West (arcsec)')
    fig.supylabel('North (arcsec)')
    fig.tight_layout()
    fig.savefig('bands.png',dpi=102)
    save('bands.csv',rows)
