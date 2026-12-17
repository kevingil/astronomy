from base226 import *
lines=dict(O3=5006.84,Oa=4958.91,Hb=4861.33,Ha=6562.8)
c=299792.458
zlo=.40896
zhi=.40975
def vac(a):
    v=a
    for _ in range(3):
        s=(1e4/v)**2
        v=a*(1+1e-8*(8342.13+2406030/(130-s)+15997/(38.9-s)))
    return v
def wave(a,z):
    v=vac(a)*(1+z)
    u=v
    for _ in range(3):u=u-(vac(u)-v)
    return u
def sample(j,lam,cut=22):
    b=min(bands,key=lambda t:abs(t+112.5-lam))
    w,f,p=load(j,b)
    u,v=p-5*ref
    i,h=np.rint([v,u]).astype(int)
    y,x=np.mgrid[-cut:cut+1,-cut:cut+1]
    sel=abs(w-lam)<18
    a=f[sel,i-cut:i+cut+1,h-cut:h+cut+1].astype(float)
    assert np.isfinite(a).all()
    return (x+h-u)*.2,(y+i-v)*.2,w[sel],a
def refdata(j,lam):
    b=min(bands,key=lambda t:abs(t+112.5-lam))
    w,f,p=load(j,b)
    star=read('../../deblend/NE-positions.csv')[0]
    u,v=p+5*np.array([float(star[k]) for k in ['x','y']])
    i,h=np.rint([v,u]).astype(int)
    y,x=np.mgrid[-11:12,-11:12]
    return (x+h-u)*.2,(y+i-v)*.2,np.nanmedian(f[abs(w-lam)<60,i-11:i+12,h-11:h+12],axis=0)
def basis(w,l,s):
    a,b=wave(l,zlo),wave(l,zhi)
    q=w-(a+b)/2
    def g(u):
        return np.exp(-.5*((w-u)/s)**2)/(np.sqrt(2*np.pi)*s)
    return np.array([g(a),g(b),q*0+1,q])
def solve(job):
    j,k=job
    l=lines[k]
    u=wave(l,(zlo+zhi)/2)
    x,y,w,f=sample(j,u)
    z={'x':x,'y':y}
    for s in [1.1,1.3,1.55]:
        M=basis(w,l,s)
        assert max(abs(M[0]@M[1]/np.linalg.norm(M[0])/np.linalg.norm(M[1])),0)<.3
        z[str(s)]=np.tensordot(np.linalg.pinv(M.T)[:2],f,axes=1)
    if k in ('O3','Ha'):
        a,b,st=refdata(j,u)
        z.update(rx=a,ry=b,star=st)
    print(j,k,flush=True)
    return z
def fit(x,y,im,lim=1.2,ctr=(0,0),ell=False):
    r=np.hypot(x-ctr[0],y-ctr[1])
    keep=r<lim
    u,v,d=x[keep],y[keep],im[keep]
    def fun(t):
        a,b,h,w,f,m,n=t[:7]
        xx,yy=(u-a)/w,(v-b)/w
        if ell:
            yy=(yy-t[7]*xx)/t[8]
        return h*np.exp(-.5*(xx**2+yy**2))+f+m*u+n*v-d
    seed=[*ctr,np.ptp(d),.35,np.median(d),0,0]
    low=[ctr[0]-.8,ctr[1]-.8,0,.12,-np.inf,-np.inf,-np.inf]
    hi=[ctr[0]+.8,ctr[1]+.8,np.inf,1.,np.inf,np.inf,np.inf]
    if ell:seed+=[0,1];low+=[-1,.4];hi+=[1,2.5]
    q=least_squares(fun,seed,bounds=(low,hi))
    a,b,h,w=q.x[:4]
    axes=np.array([1,1]) if not ell else np.linalg.svd([[1,0],[q.x[7],q.x[8]]],compute_uv=False)
    return dict(west=a,north=b,amp=h,fwhm=w*2.355,major=w*2.355*axes[0],minor=w*2.355*axes[1],scatter=mad(q.fun,scale='normal'),bound=int(any(q.active_mask) or not q.success))
def extract():
    jobs=[(j,k) for j in range(4) for k in lines]
    with ThreadPoolExecutor(2) as pool:res=dict(zip(jobs,pool.map(solve,jobs)))
    fits=[];maps={}
    for (j,k),d in res.items():
        for s in [1.1,1.3,1.55]:
            for lim in [1.,1.2,1.45]:
                for typ in ['line','star']:
                    if typ=='star' and (s!=1.3 or 'star' not in d):continue
                    a,b,im=(d['x'],d['y'],d[str(s)][1]) if typ=='line' else (d['rx'],d['ry'],d['star'])
                    fits.append(dict(block=j,k=k,s=s,lim=lim,typ=typ,**fit(a,b,im,lim)))
        y,x=np.mgrid[-15:16,-20:16]
        for m,t in enumerate(['blue','red']):
            maps[f'{j}{k}{t}']=map_coordinates(d['1.3'][m],[y-d['y'][0,0]*5,x-d['x'][0,0]*5],order=1).astype('f')
    save('native.csv',fits)
    np.savez_compressed('maps.npz',**maps)
if __name__=='__main__':extract()
