from examine import *
from scipy.optimize import least_squares
from fit import rest
from scipy.ndimage import map_coordinates
def selections():
    t=read('results.csv')
    for i,peaks0 in [(0,[242,236]),(2,[530,527]),(6,[275]),(15,[530,527])]:
        row=t[i]
        z=float(row['z'])
        k=0 if i in [0,6] else 2
        xy=np.array([2*(int(t[k][c])-82) for c in ('k','i')])
        pos=[]
        for idx in peaks0:
            q=next(row for row in read('neighbors.csv') if row['id']==str(idx))
            pos.append([float(q[c]) for c in ('west','north')])
        for name,lam in rest.items():
            l=lam*(1+z)
            if l>9250:continue
            b=min(bands,key=lambda b:abs(l-b-112.5))
            yield b,(i,z,peaks0,xy,np.array(pos),name,l)
def lines(v,f,name,lam,rest_air=None):
    if rest_air is None:rest_air=rest[name]
    t=v-lam
    def model(q):
        u,width,amp,level,slope=q[:5]
        def g(delta):
            return np.exp(-.5*((t-delta-lam*u/299792.458)/width)**2)
        if name=='OII':
            l=lam/rest_air
            profile=(g(-1.388*l)+q[-1]*g(1.395*l))/(1+q[-1])
        else:profile=g(0)
        return level+slope*t+amp*profile
    off=abs(t)>12
    rms=mad(f[off],scale='normal')
    bg=np.median(f[off])
    extra=([1.2],[.35],[1.55]) if name=='OII' else ([],[],[])
    def loss(q):return (model(q)-f)[abs(t)<13]
    r=min((least_squares(loss,[u,1.7,max(.1,np.max(f[abs(t)<6])-bg),bg,0]+extra[0],
            bounds=([-260,.85,0,-np.inf,-np.inf]+extra[1],[260,4.,np.inf,np.inf,np.inf]+extra[2])) for u in (-85,85)),key=lambda t:t.cost)
    v,w,amp=r.x[:3]
    return dict(velocity=v,z=lam/rest_air*(1+v/299792.458)-1,sigma=w,height=amp,contrast=amp/max(.001,rms),ratio=r.x[-1] if name=='OII' else '',flux=amp*w*np.sqrt(2*np.pi))
def run(j):
    jobs=list(selections())
    spectra={}
    maps={}
    for b in sorted(set(k for k,t in jobs)):
        w,d,xy=load(j,b)
        for k,(i,z,ids,offset,p,name,l) in jobs:
            if k!=b:continue
            x0,y0=offset+xy
            x=np.arange(max(int(x0)-22,0),min(int(x0)+23,d.shape[2]))
            y=np.arange(max(int(y0)-22,0),min(int(y0)+23,d.shape[1]))
            u,v=np.meshgrid((x-x0)*.2,(y-y0)*.2)
            wave=l+np.arange(-22,22.1,1.25)
            ix=np.searchsorted(w,wave)
            assert ix.min()>0 and ix.max()<len(w)
            a=d[:,y[:,None],x].astype(float)
            f=((wave-w[ix-1])/(w[ix]-w[ix-1]))[:,None,None]
            g=(1-f)*a[ix-1]+f*a[ix]
            du,dv=u-p[:,0,None,None],v-p[:,1,None,None]
            sep=np.hypot(du,dv)
            outer=(sep.min(axis=0)>2.7)&(sep.min(axis=0)<4)
            g-=np.nanmedian(g[:,outer],axis=1)[:,None,None]
            off=abs(wave-l)>12
            diff=g-np.median(g[off],axis=0)
            on=abs(wave-l)<(8 if name=='OII' else 5)
            im=np.sum(diff[on],axis=0)*1.25
            sy,sx=np.mgrid[-27:28,-27:28]*.1
            maps[(i,name)]=map_coordinates(im,[sy*5+y0-y[0],sx*5+x0-x[0]],order=1,cval=np.nan)
            for sig in [.32,.42]:
                sel=(sep.min(axis=0)<1.65)&np.all(np.isfinite(g),axis=0)
                R=np.exp(-.5*(sep[:,sel]/sig)**2)
                A=np.vstack([R,np.ones(sel.sum()),u[sel],v[sel]])
                fit=np.linalg.lstsq(A.T,g[:,sel].T,rcond=None)[0]
                for n,idx in enumerate(ids):spectra[(i,idx,name,sig)]=fit[n]
            for n,idx in enumerate(ids):spectra[(i,idx,name,0)]=np.nanmean(g[:,sep[n]<.36],axis=1)
    print('finished',j,flush=True)
    return spectra,maps
def collect():
    with ThreadPoolExecutor(2) as pool:allrows=list(pool.map(run,range(4)))
    data={}
    rows=[]
    for stage,selected in [('early',allrows[:2]),('later',allrows[2:]),('both',allrows)]:
        for k,(i,z,ids,offset,p,name,l) in selections():
            wave=l+np.arange(-22,22.1,1.25)
            key=f'{i}-{name}-{stage}'
            data[key]=np.mean([r[1][(i,name)] for r in selected],axis=0)
            for idx in ids:
                for sig in [.32,.42,0]:
                    spec=np.mean([r[0][(i,idx,name,sig)] for r in selected],axis=0)
                    data[key+'-'+str(idx)+'-'+str(sig)]=spec
                    rows.append(dict(trial=i,id=idx,line=name,stage=stage,model=sig,**lines(wave,spec,name,l)))
    save('lines.csv',rows)
    np.savez_compressed(cache/'perimeter-lines.npz',**data)
if __name__=='__main__':collect()
