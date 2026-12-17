from native import *
from scipy.sparse import csr_matrix
def vacuum(w):
    v=w
    for _ in range(3):
        s=(1e4/v)**2
        v=w*(1+1e-8*(8342.13+2406030/(130-s)+15997/(38.9-s)))
    return v
def obs(w):
    v=vacuum(w)*vacuum(7059.15)/vacuum(5006.84)
    for _ in range(3):v-=vacuum(v)-vacuum(w)*vacuum(7059.15)/vacuum(5006.84)
    return v
sets={'O3':[5006.84],'weak':[4958.91],'Hb':[4861.33],'Ha':[6562.8],'O2':[3726.032,3728.815]}
pred={k:np.array([obs(w) for w in v]) for k,v in sets.items()}
target=read('results.csv')[379]
def locations():
    i,j=np.mgrid[-12:13,-12:13]
    ok=(i*i+j*j<=144)&(i*i+j*j>=3)
    return np.vstack([[0,0],np.column_stack([j[ok],i[ok]])*1.6])
def spatial(p,shape,scale=.35):
    x0,y0=centerof(target,p)+[1.05,.2]
    ans=[]
    sy,sx=np.mgrid[-7:8,-7:8]
    for u,v in locations()*5+[x0,y0]:
        x=sx+int(round(u));y=sy+int(round(v))
        dx=(x-u)*.2;dy=(y-v)*.2
        ok=(dx*dx+dy*dy<1.4**2)&(x>=0)&(x<shape[1])&(y>=0)&(y<shape[0])
        a,b=dx[ok],dy[ok]
        m=np.array([np.exp(-.5*(a*a+b*b)/scale**2),a**0,a,b])
        weight=np.linalg.solve(m@m.T,m)[0]*(2*np.pi*(scale/.2)**2)
        ans.append((y[ok]*shape[1]+x[ok],weight))
    return csr_matrix((np.concatenate([w for i,w in ans]),np.concatenate([i for i,w in ans]),np.cumsum([0]+[len(i) for i,w in ans])),shape=(len(ans),np.prod(shape)))
def specweights(w,lams,s=1.3):
    mw=w-lams.mean()
    ok=abs(mw)<13
    template=np.exp(-.5*((w[None,:]-lams[:,None])/s)**2).mean(0)/(np.sqrt(2*np.pi)*s)
    m=np.array([template,mw*0+1,mw])*ok
    return np.linalg.solve(m@m.T,m)[0]
def runline(item):
    j,k=item
    lams=pred[k]
    b=min(bands,key=lambda u:abs(u+112.5-lams.mean()))
    w,a,p=load(j,b)
    sel=abs(w-lams.mean())<22
    a=a[sel].astype(float)
    w=w[sel]
    vals=spatial(p,a.shape[1:])@a.reshape(len(a),-1).T
    f=vals@specweights(w,lams)
    x,y,d=cut(w,a,p,target)
    line=np.tensordot(specweights(w,lams),d,axes=1)
    print(j,k,round(f[0]),flush=True)
    return f,vals[0],w,x,y,line
def run():
    jobs=[(j,k) for j in range(4) for k in pred]
    with ThreadPoolExecutor(3) as pool:ans=list(pool.map(runline,jobs))
    A=np.array([r[0] for r in ans]).reshape(4,len(pred),-1)
    compact={f'{j}-{k}-{key}':v.astype('f') for (j,k),a in zip(jobs,ans) for key,v in zip(['spec','w','x','y','im'],a[1:])}
    np.savez_compressed('compact.npz',flux=A.astype('f'),**compact)
    summary(A)
def summary(A):
    stats=[];comb=[]
    for key,data in [('first',A[:2]),('last',A[2:]),('both',A)]:
        f=data.mean(0)
        ok=np.all(np.isfinite(f),axis=0)
        f=f[:,ok]
        assert ok[0]
        med=np.median(f[:,1:],axis=1)
        s=mad(f[:,1:],axis=1,scale='normal')
        z=(f-med[:,None])/s[:,None]
        for i,k in enumerate(pred):
            stats.append(dict(group=key,line=k,lam=pred[k].mean(),flux=f[i,0],median=med[i],scatter=s[i],score=z[i,0],n=len(z[i])-1,larger=int(sum(z[i,1:]>=z[i,0]))))
        joint=np.clip(z[1:],-5,5).sum(0)
        comb.append(dict(group=key,n=len(joint)-1,larger=int(sum(joint[1:]>=joint[0])),value=joint[0],ratio=f[0,0]/f[1,0]))
        print(key,np.round(z[:,0],2),comb[-1])
    save('supports.csv',stats);save('joint.csv',comb)
if __name__=='__main__':run()
