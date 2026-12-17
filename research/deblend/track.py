from layers import *
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix
from scipy.stats import median_abs_deviation as mad
names=['O2','Hb','O3']
samples=np.arange(-24,24.1,1.25)
def apertures(x,y):
    arr=[]
    for i in range(8):
        for a in np.deg2rad(np.arange(15,375,15)):
            along=-x*np.sin(a)-y*np.cos(a)
            across=x*np.cos(a)-y*np.sin(a)
            arr.append((abs(along-(3+2*i))<1)&(abs(across)<.85))
    for a,b in [(0,0),(-5.2,-7.65)]:
        for r in [.65,1.2,1.8]:arr.append(np.hypot(x-a,y-b)<r)
    m=csr_matrix(np.array(arr,dtype='f').reshape(len(arr),-1))
    return m
def collect(j):
    a,b,dir,prefix,off=field('NE')
    x,y=origin('south')
    out={}
    for name in names:
        lam=lines[name]*1.431
        k=min(bands,key=lambda k:abs(k+112.5-lam))
        f=np.load(dir/f'{j}-{k}.npz')
        cube=f['flux']
        assert hashlib.sha256(cube.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        q,u=np.indices(cube.shape[1:])
        A=apertures((u-u0)*.2-x,(q-v0)*.2-y)
        v=f['wave']-lam
        mask=abs(v)<28
        h=cube[mask].reshape(mask.sum(),-1).T.astype('f')
        n=A@np.isfinite(h).astype('f')
        flux=(A@np.nan_to_num(h))/np.maximum(n,1)
        flux[n<.85*np.asarray(A.sum(axis=1))]=np.nan
        g=np.array([np.interp(samples,v[mask],s) for s in flux])
        counts=np.asarray(A.sum(axis=1)).ravel()
        r=g[:-6].reshape(8,24,-1)
        residual=r-np.nanmedian(r,axis=1)[:,None,:]
        added=[]
        for t in [0,3]:
            sub=g[-6+t]-((g[-6+t+2]*counts[-6+t+2]-g[-6+t+1]*counts[-6+t+1])/(counts[-6+t+2]-counts[-6+t+1]))
            added.append(sub)
        out[name]=np.vstack([residual.reshape(-1,len(samples)),added])
    return out
def profile(v,s,r,name):
    n0=lines[name]
    def g(l):
        x=l*1.431*(1+v/299792.458)-n0*1.431
        return np.exp(-.5*((samples-x)/s)**2)
    return (g(3726.032)+r*g(3728.815))/(1+r) if name=='O2' else g(n0)
def fit(spec,name):
    off=abs(samples)>13
    if not np.isfinite(spec).all():return [np.nan]*7
    level=np.median(spec[off])
    s=mad(spec[off],scale='normal')
    def error(p):
        v,width,amp,base,sl=p[:5]
        r=p[-1] if name=='O2' else 1.
        return (base+sl*samples+amp*profile(v,width,r,name)-spec)
    add=([1],[.35],[1.55]) if name=='O2' else ([],[],[])
    best=None
    for vel in [-180,0,180]:
        t=least_squares(error,[vel,1.65,max(spec.max()-level,.1),level,0]+add[0],bounds=([-360,.85,0,-np.inf,-np.inf]+add[1],[360,4,np.inf,np.inf,np.inf]+add[2]))
        if best is None or t.cost<best.cost:best=t
    v,w,h=best.x[:3]
    ratio=best.x[-1] if name=='O2' else np.nan
    return v,w,ratio,h*w*np.sqrt(2*np.pi),h/max(s,1.e-5),np.std(best.fun),level
def run():
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(collect,range(4)))
    fits_rows=[]
    controls=[]
    sp={}
    for name in names:
        for label,ids in [('first',[0,1]),('later',[2,3]),('all',[0,1,2,3])]:
            a=np.nanmean([out[j][name] for j in ids],axis=0)
            sp[name+label]=a
            for i in range(10):
                n=24*i if i<8 else i-10
                spec=a[n]
                v,w,r,area,peak,rms,level=fit(spec,name)
                region=3+i*2 if i<8 else ['core','side'][i-8]
                weight=profile(0,1.8,1.,name)
                def score(b):return (b-np.nanmedian(b[...,abs(samples)>13],axis=-1)[...,None])@weight
                rank=np.nan
                if i<8:
                    q=score(a[n:n+24])
                    rank=1+int((q[1:]>q[0]).sum())
                    for l,ht in enumerate(q):controls.append(dict(line=name,group=label,bin=region,angle=15*(l+1),contrast=ht))
                fits_rows.append(dict(line=name,group=label,bin=region,velocity=v,width=w,ratio=r,area=area,peak_over_mad=peak,rms=rms,level=level,fixed=score(spec),rank=rank))
    save('profiles.csv',fits_rows)
    save('rotations.csv',controls)
    np.savez_compressed(cache/'track-data.npz',**sp)
if __name__=='__main__':run()
