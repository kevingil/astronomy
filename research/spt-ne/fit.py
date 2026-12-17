"""Measure native emission peaks and unconstrained line ratios for the two outliers."""
from retrieve import base,cache,save,read,np
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
from astropy.cosmology import Planck18
import warnings

rest={'OII':3727.42,'Hb':4861.33,'weak':4958.91,'OIII':5006.84,'Ha':6562.8}
def arrays(k,j):
    d=np.load(cache/f'spec-{k}-{j}.npz')
    x,y=np.meshgrid(d['x'],d['y'])
    return d['v'],d['flux'].astype(float),x,y

def image(v,a,lam):
    on=abs(v-lam)<=3.25
    off=(abs(v-lam)>9)&(abs(v-lam)<23)
    return 1.25*(a[on].sum(0)-a[off].mean(0)*on.sum())

def centroid(im,x,y):
    ok=(np.hypot(x,y)<1.25)&np.isfinite(im)
    a,b=x[ok],y[ok]
    def residual(p):
        dx,dy,s,amp,bg=p
        return bg+amp*np.exp(-.5*((a-dx)**2+(b-dy)**2)/s**2)-im[ok]
    return least_squares(residual,[.1,-.1,.35,im[ok].max(),0],bounds=([-.65,-.65,.17,0,-np.inf],[.65,.65,.8,np.inf,np.inf])).x

def extract(v,a,x,y,dx,dy):
    r=np.hypot(x-dx,y-dy)
    mask=r<.62
    ann=(r>1.0)&(r<1.55)
    sky=np.nanmedian(a[:,ann],axis=1)
    return np.sum(a[:,mask],axis=1)-sky*mask.sum()

def fit(v,f,lam):
    ok=(abs(v-lam)<30)&np.isfinite(f)
    a,b=v[ok]-lam,f[ok]
    use=(abs(a)>7)&(abs(a)<18)
    bg=np.median(b[use])
    rms=mad(b[abs(a)>7],scale='normal')
    def residual(p):
        mu,s,amp,level,slope=p
        return level+slope*a+amp*np.exp(-.5*((a-mu)/s)**2)-b
    p=least_squares(lambda q:residual(q)[abs(a)<14],[0,1.4,b[abs(a)<3].max()-bg,bg,0],
           bounds=([-3,.7,-np.inf,-np.inf,-np.inf],[3,4,np.inf,np.inf,np.inf])).x
    return p[0]+lam,p[1],np.sqrt(2*np.pi)*p[1]*p[2],p[2]/rms

def run():
    rows=[]
    for k in [84,116,17,97,146,170]:
        t=read(base/'discoveries.csv')[k]
        z=float(t['z'])
        for j in range(4):
            v,a,x,y=arrays(k,j)
            for name,l in rest.items():
                lam=l*(1+z)
                if not 4830<lam<9271: continue
                im=image(v,a,lam)
                if np.isfinite(im[np.hypot(x,y)<.6]).mean()<.9: continue
                u,w,s,amp,bg=centroid(im,x,y)
                f=extract(v,a,x,y,.17 if k==84 else 0,-.17 if k==84 else 0)
                mu,width,flux,snr=fit(v,f,lam)
                rows.append(dict(id=k,j=j,line=name,air=round(mu,4),z=round(mu/l-1,7),
                        sigma=round(width,3),flux=round(flux,2),peak_scatters=round(snr,2),
                        west=round(u,3),north=round(w,3),spatial_sigma=round(s,3)))
    save(base/'line-fits.csv',rows)

if __name__=='__main__':
    run()
