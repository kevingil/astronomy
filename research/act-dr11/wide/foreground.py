from scan import *
from scipy.sparse import csr_matrix
def kernel(u,v,shape):
    y,x=np.mgrid[-6:7,-6:7]
    rows=[]
    for a,b in zip(u,v):
        X=x+int(round(a));Y=y+int(round(b))
        r=np.hypot(X-a,Y-b)
        sel=r<4.25
        assert min(X.min(),Y.min(),shape[1]-1-X.max(),shape[0]-1-Y.max())>=0
        g=np.exp(-.5*(r[sel]/1.75)**2)
        rows.append((Y[sel]*shape[1]+X[sel],g/(g@g)*2*np.pi*1.75**2))
    return csr_matrix((np.concatenate([w for i,w in rows]),np.concatenate([i for i,w in rows]),np.cumsum([0]+[len(i) for i,w in rows])),shape=(len(rows),np.prod(shape)))
Yc,Xc=np.mgrid[-6:7,-6:7]
use=(np.hypot(Xc,Yc)<=6)&(np.hypot(Xc,Yc)>1.7)
dx=np.r_[0,Xc[use]*.8];dy=np.r_[0,Yc[use]*.8]
def process(job):
    k,j=job
    for attempt in range(3):
        try:
            w,f,c,m=get(j,predict(k).mean(),22)
            break
        except Exception:
            if attempt==2:raise
    ref=read('reg.csv')[j]
    m['k']=k
    d={}
    for i in [0,4]:
        target=read('early.csv')[i]
        x,y=c.all_world2pix(float(target['ra']),float(target['dec']),0)
        x=x+float(ref['sx']);y=y+float(ref['sy'])
        fx=x+dx*5;fy=y+dy*5
        WB=kernel(fx,fy,f.shape[1:])
        spectra=WB@f.reshape(len(w),-1).T
        L=predict(k)
        side=(abs(w-L.mean())>9)&(abs(w-L.mean())<16)
        usable=np.isfinite(spectra).all(1)
        if not usable[0]:
            good=np.isfinite(f).all(0).ravel()
            b=WB.getrow(0).toarray()[0]
            assert b[good].sum()>.9*b.sum()
            spectra[0]=b[good]@f.reshape(len(w),-1)[:,good].T*b.sum()/b[good].sum()
            usable[0]=True
        continuum=np.median(spectra[:,side],axis=1)
        norms=spectra/continuum[:,None]
        ok=usable&(continuum>max(0,np.nanmedian(continuum[usable])*.25))
        v=np.hypot(dx[:,None]-dx,dy[:,None]-dy)
        A=np.zeros_like(spectra)*np.nan
        count=[]
        for n,s in enumerate(spectra):
            if not usable[n]:continue
            local=ok&(v[n]>1.45)&(v[n]<3.55)&(v[0]>1.45)
            if local.sum()<6:continue
            A[n]=s-continuum[n]*np.median(norms[local],axis=0)
            if n==0:count.append(local.sum())
        assert count
        pr=f'{i}-{j}-{k}'
        B=np.stack([np.exp(-.5*((w[:,None]-L)/1.35)**2).mean(1)/(np.sqrt(2*np.pi)*1.35),w*0+1,w-L.mean()])*(abs(w-L.mean())<13.5)
        d[pr]=np.stack([w,spectra[0],A[0]])
        d[pr+'flux']=A@np.linalg.pinv(B.T)[0]
        d[pr+'meta']=np.array([count[0],continuum[0],usable.sum()])
    print(j,k,flush=True)
    return m,d
if __name__=='__main__':
    jobs=[(k,j) for k in ['O3','weak','Hb','O2'] for j in range(5)]
    with ThreadPoolExecutor(3) as pool:results=list(pool.map(process,jobs))
    save('background.csv',[m for m,d in results])
    np.savez_compressed('foreground.npz',**{k:q for t,d in results for k,q in d.items()})
