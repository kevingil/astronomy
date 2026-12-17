"""Test a smooth split along the fitted VIS major axis at fixed line wavelengths."""
from archives import *
from grid import load,center,bands,np
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation
C=299792.458
def fit(t,y):
    def fun(v):
        a,m,s,b,d=v
        return a*np.exp(-.5*((t-m)/s)**2)+b+d*t-y
    def jac(v):
        a,m,s,b,d=v
        r=(t-m)/s
        p=np.exp(-.5*r**2)
        return np.array([p,p*a*r/s,p*a*r*r/s,t**0,t]).T
    sky=np.median(y[abs(t)>5])
    f=least_squares(fun,[max(y.max()-sky,.01),0,1.45,sky,0],jac=jac,
                    bounds=([0,-3,.75,-np.inf,-np.inf],[np.inf,3,3.5,np.inf,np.inf]),max_nfev=75)
    return f.x, int(bool(np.any(f.active_mask)) or not f.success)
def process(j):
    stats=[]
    controls=[]
    previous=None
    for line,r0 in [('Hb',4861.33),('weak',4958.91),('OIII',5006.84),('Ha',6562.8)]:
        lam=r0*1.32047
        b=min(bands,key=lambda b:abs(b+112.5-lam))
        if b!=previous:
            wave,d,xy=load(j,b)
            previous=b
        x0,y0=xy-np.array(offset(*center))/.2
        pick=abs(wave-lam)<9
        t=wave[pick]-lam
        assert t.min()<-7 and t.max()>7
        y,x=np.mgrid[-12:13,-12:13]
        y,x=y.ravel(),x.ravel()
        y=y+int(round(y0))
        x=x+int(round(x0))
        w,n=(x-x0)*.2,(y-y0)*.2
        radius=np.hypot(w,n)
        sky=(radius>1.55)&(radius<2.2)
        use=radius<.81
        def get(dx,dy):
            if x.min()+dx<0 or y.min()+dy<0 or x.max()+dx>=d.shape[2] or y.max()+dy>=d.shape[1]:return
            z=d[np.where(pick)[0][:,None],y+dy,x+dx].astype(float)
            if not np.all(np.isfinite(z[:,use|sky])):return
            return np.where(use[None,:],z-np.median(z[:,sky],axis=1)[:,None],0)
        actual=get(0,0)
        assert actual is not None
        blanks=[]
        for dist in [4,6,8,10]:
            for direction in range(16):
                theta=direction*np.pi/8
                dx,dy=np.rint(dist*5*np.array([np.cos(theta),np.sin(theta)])).astype(int)
                stamp=get(dx,dy)
                if stamp is not None:blanks.append((dx,dy,stamp))
        for ap in [.6,.8]:
            inside=radius<ap
            a,m,s,h,l=fit(t,actual[:,inside].sum(axis=1))[0]
            signal=a*np.exp(-.5*((t-m)/s)**2)+h+l*t
            for angle in [76,166]:
                rad=np.radians(angle)
                p=-w*np.sin(rad)+n*np.cos(rad)
                weights=inside[None,:]*(1+np.array([[1],[-1]])*np.tanh(p/.2))
                norm=(weights@np.exp(-.5*(radius/.35)**2))
                norm/=norm.sum()
                def measure(Y):
                    (e,be),(o,bo)=[fit(t,q) for q in Y]
                    return (e[1]-o[1])*C/lam,be+bo,e[1],o[1]
                dif,f,pm,mm=measure(weights@actual.T)
                noise=[]
                desc=dict(j=j,line=line,ap=ap,pa=angle)
                for dx,dy,stamp in blanks:
                    v,fail,_,_=measure(weights@stamp.T+norm[:,None]*signal)
                    controls.append(dict(**desc,dx=dx,dy=dy,v=v,flag=fail))
                    if not fail:noise.append(v)
                arr=np.array(noise)
                stats.append(dict(**desc,velocity=dif,flag=f,plus=pm+lam,minus=mm+lam,width=s,n=len(noise),
                       med=np.median(arr),scatter=median_abs_deviation(arr,scale='normal'),exceed=sum(abs(arr)>=abs(dif))))
    print('block',j,len(controls),flush=True)
    return stats,controls
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as pool:out=list(pool.map(process,range(4)))
    for name,index in [('velocities',0),('controls',1)]:
        save(name+'.csv',[r for g in out for r in g[index]])
