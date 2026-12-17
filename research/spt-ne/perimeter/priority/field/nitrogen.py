"""Localize the weaker [N II] feature with a tilted residual background."""
from excitation import *
from scipy.optimize import least_squares
from astropy.cosmology import Planck18
def measure_n(j):
    lam=6583.45*1.32047
    wave,d,xy=load(j,8625)
    x0,y0=xy-np.array(offset(*center))/.2
    y,x=np.mgrid[-10:11,-10:11]
    y=y.ravel()+int(round(y0))
    x=x.ravel()+int(round(x0))
    w,n=(x-x0)*.2,(y-y0)*.2
    inside=np.hypot(w,n)<1.45
    w,n=w[inside],n[inside]
    rival=np.array(offset(62.80337538,-48.31696603))
    out=[]
    for window in [9,12]:
        k=abs(wave-lam)<window
        v=wave[k]-lam
        kernel=np.exp(-.5*(v/1.75)**2)/(1.75*np.sqrt(2*np.pi))
        wt=np.linalg.pinv(np.stack([kernel,v**0,v],axis=1))[0]
        f=wt@d[np.where(k)[0][:,None],y[inside],x[inside]].astype(float)
        assert np.isfinite(f).all()
        def fun(z):
            a,b,s,amp,c,h,l=z
            return amp*np.exp(-.5*((w-a)**2+(n-b)**2)/s**2)+c+h*w+l*n-f
        fit=least_squares(fun,[0.,0.,.33,55,0,0,0],bounds=([-.95,-.95,.20,0,-np.inf,-np.inf,-np.inf],[.95,.95,.60,np.inf,np.inf,np.inf,np.inf]))
        a,b,s,amp=fit.x[:4]
        out.append(dict(j=j,window=window,west=a,north=b,sigma=s,amplitude=amp,flag=int(np.any(fit.active_mask) or not fit.success),fg=np.hypot(a,b),bg=np.linalg.norm(rival-[a,b])))
    return out
if __name__=='__main__':
    a=[r for j in range(4) for r in measure_n(j)]
    save('nitrogen.csv',a)
    for q in a:print(q['j'],q['window'],q['flag'],np.round([q['fg'],q['bg'],q['sigma']],3))
