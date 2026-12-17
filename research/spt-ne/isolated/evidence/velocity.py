from loaddeep import *
from grid import bands,load
from scipy.sparse import csr_matrix
extra={'Hg':4340.47,'Hd':4101.74,'Ne':3868.76,'auroral':4363.21}
lams={k:v for k,v in targets.items() if k!='O3'}
lams.update({k:np.array([predict(v)]) for k,v in extra.items()})
vel=np.arange(-900,901,15)
y,x=np.mgrid[-6:7,-6:7]*.2
def offsets(c,shape):
    rows=[]
    iy,ix=np.mgrid[-7:8,-7:8]
    for u,v in np.c_[x.ravel(),y.ravel()]*5+c:
        i=ix+round(u);j=iy+round(v)
        a,b=(i-u)*.2,(j-v)*.2
        ok=np.hypot(a,b)<1.4
        a,b=a[ok],b[ok]
        M=np.array([np.exp(-.5*(a*a+b*b)/.35**2),a**0,a,b])
        rows.append(((j*shape[1]+i)[ok],np.linalg.solve(M@M.T,M)[0]*2*np.pi*(.35/.2)**2))
    return csr_matrix((np.concatenate([v for i,v in rows]),np.concatenate([i for i,v in rows]),np.cumsum([0]+[len(i) for i,v in rows])),shape=(x.size,np.prod(shape)))
def extract(item):
    j,k=item
    a=lams[k]
    u=a.mean()
    b=min(bands,key=lambda r:abs(u-r-112.5))
    w,f,p=load(j,b)
    w0=w
    I=abs(w-u)<48
    A=f[I].astype(float)
    w=w[I]
    B=spatial(p,A.shape[1:])
    F=B@A.reshape(len(w),-1).T
    if k in extra:
        assert w.min()<u-13 and w.max()>u+13,(k,u,w.min(),w.max())
        G=specweights(w,a)
        return [F[:,G!=0]@G[G!=0]]
    c=centerof(target,p)+[1.05,.2]
    S=offsets(c,A.shape[1:])@A.reshape(len(w),-1).T
    assert np.allclose(S[x.size//2],F[0])
    assert w.min()<u-13-u*.0031 and w.max()>u+13+u*.0031,(k,u,w.min(),w.max())
    weights=np.array([specweights(w,a*(1+v/299792.458)) for v in vel])
    return F@weights.T,S@weights[len(vel)//2]
def run():
    with ThreadPoolExecutor(2) as pool:
        for k in lams:
            ans=list(pool.map(extract,[(j,k) for j in range(4)]))
            yield k,ans
            print(k,flush=True)
if __name__=='__main__':
    print([(k,a.mean(),(a.mean()-4800)%225) for k,a in lams.items()],flush=True)
def project():
    raw=dict(run())
    V=np.stack([[i[0] for i in raw[k]] for k in list(lams)[:4]])
    S=np.stack([[i[1] for i in raw[k]] for k in list(lams)[:4]])
    assert np.all(np.isfinite(V)) and np.all(np.isfinite(S))
    d={};sc=[];oth=[];other=[]
    for key,sel in [('early',slice(0,2)),('late',slice(2,4)),('all',slice(0,4))]:
        A=V[:,sel].mean(1)
        m=np.median(A[:,1:],axis=1)
        s=mad(A[:,1:],axis=1,scale='normal')
        z=(A-m[:,None])/s[:,None]
        h=len(vel)//2
        b=(S[:,sel].mean(1)-m[:,h,None])/s[:,h,None]
        C=np.clip(z,-5,5).sum(0)
        P=np.clip(b,-5,5).sum(0).reshape(x.shape)
        i=np.argmax(C[0]);r=np.unravel_index(P.argmax(),P.shape)
        assert np.isclose(P[6,6],C[0,h])
        sc.append(dict(group=key,score=C[0,h],vbest=vel[i],vscore=C[0,i],west=x[r],north=y[r],peak=P[r],higher=sum(C[1:,h]>=C[0,h]),max_higher=sum(C[1:].max(axis=1)>=C[0,i])))
        d[key+'spatial']=b.reshape(4,*x.shape)
        d[key+'vel']=z[:,0]
        d[key+'other']=C[:,h]
        d[key+'max']=C.max(axis=1)
        for j in np.where(C[:,h]>=C[0,h])[0]:
            a1,a2=locations()[j]
            other.append(dict(group=key,j=j,west=a1,north=a2,score=C[j,h],**dict(zip(list(lams)[:4],z[:,j,h]))))
        for k in extra:
            u=lams[k][0]
            t=np.stack([i[0] for i in raw[k]])[sel].mean(0)
            ok=not (5770<u<6000) and np.isfinite(t[0]) and np.isfinite(t).sum()>405
            oth.append(dict(group=key,line=k,wave=u,n=np.isfinite(t[1:]).sum(),flux=t[0] if ok else '',score=(t[0]-np.nanmedian(t[1:]))/mad(t[1:],scale='normal',nan_policy='omit') if ok else '',usable=int(ok)))
    save('velocity.csv',sc)
    save('faint.csv',oth)
    save('other.csv',other)
    np.savez_compressed('slices.npz',**d)
if __name__=='__main__':project()
