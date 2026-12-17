from host226 import u,v
from line226 import *
from astropy.cosmology import Planck18
def extract(job):
    j,k=job
    l=lines[k]
    a,b=[wave(l,z) for z in (zlo,zhi)]
    x,y,w,f=sample(j,(a+b)/2)
    r=np.hypot(x-u,y-v)
    out=[]
    for sig in [.3,.35,.4]:
        G=np.exp(-.5*(r/sig)**2)
        for method in ('raw','plane'):
            use=r<1.4
            M=np.array([G,x*0+1,x,y])[:,use]
            wt=np.linalg.pinv(M[:1] if method=='raw' else M)[...,0]*2*np.pi*(sig/.2)**2
            spec=f[:,use]@wt
            for model in ('one','both'):
                def fit(p):
                    mu,s,amp,h,d=p[:5]
                    val=h+d*(w-b)+amp*np.exp(-.5*((w-mu)/s)**2)
                    if model=='both':val+=p[5]*np.exp(-.5*((w-a)/1.30)**2)
                    return val-spec
                seed=[b,1.3,180,np.median(spec),0]
                low=[b-3,.7,0,-np.inf,-np.inf]
                high=[b+3,3,np.inf,np.inf,np.inf]
                if model=='both':
                    seed+=[0]
                    low+=[-np.inf]
                    high+=[np.inf]
                q=least_squares(fit,seed,bounds=(low,high))
                mu,s,amp=q.x[:3]
                z=vac(mu)/vac(l)-1
                out.append(dict(j=j,k=k,sig=sig,method=method,model=model,mu=mu,width=s,z=z,dv=(z-zlo)*c/(1+zlo),amp=amp,contrast=amp/mad(q.fun,scale='normal'),bound=int(any(q.active_mask) or not q.success)))
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:rows=sum(pool.map(extract,[(j,k) for j in range(4) for k in lines]),[])
    save('centers.csv',rows)
    for k in lines:
        for method in ('raw','plane'):
            for model in ('one','both'):
                q=[r for r in rows if r['k']==k and r['method']==method and r['model']==model]
                a=np.array([r['z'] for r in q])
                print(k,method,model,*(round(t,6) for t in [a.min(),np.median(a),a.max()]),sum(r['bound'] for r in q))
    print(Planck18.luminosity_distance(zhi),Planck18.lookback_time(zhi))
