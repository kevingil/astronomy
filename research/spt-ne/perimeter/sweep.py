"""In-memory extractions on uncovered grid centers and normalizing sites."""
import sys,hashlib
from pathlib import Path
sys.path.insert(0,'..')
from grid import load,center,bands,np,offsets,cache
from retrieve import save,read
from search import scan,names,indices,reference,catalog
from scipy.sparse import csr_matrix
from scipy.ndimage import distance_transform_edt,map_coordinates,gaussian_filter1d,uniform_filter1d
from concurrent.futures import ThreadPoolExecutor
from scipy.stats import median_abs_deviation as mad
axis=np.arange(-82,83)
X,Y=np.meshgrid(axis,axis)
def sites():
    ref=(X%4==0)&(Y%4==0)&(np.maximum(abs(X),abs(Y))<=52)
    mask=np.maximum(abs(X),abs(Y))>70
    ok=np.ones_like(X,bool)
    for j in range(4):
        _,d,xy=load(j,6600)
        dist=distance_transform_edt(np.pad(np.isfinite(d[100]),1))[1:-1,1:-1]
        ok&=map_coordinates(dist,[Y*2+xy[1],X*2+xy[0]],order=1)>=6
    i,k=np.where(ok&(ref|mask))
    save('sites.csv',[dict(i=a,k=b,edge=int(mask[a,b]),west=round(X[a,b]*.4,1),north=round(Y[a,b]*.4,1)) for a,b in zip(i,k)])
    print('sites',len(i),mask[i,k].sum(),flush=True)
def grid():
    q=read('sites.csv')
    return np.array([[int(r[t]) for r in q] for t in ('i','k','edge')])
def spatial(xy,shape):
    i,k,_=grid()
    x0=2*X[i,k]+xy[0]
    y0=2*Y[i,k]+xy[1]
    dy,dx=np.mgrid[-5:6,-5:6].reshape(2,-1)
    y,x=np.rint(y0[:,None]+dy).astype(int),np.rint(x0[:,None]+dx).astype(int)
    r2=(x-x0[:,None])**2+(y-y0[:,None])**2
    a=np.where(r2<=25,np.exp(-.5*r2/1.7**2),0)
    a/=a.sum(axis=1)[:,None]
    j,h=np.where(a>0)
    return csr_matrix((a[j,h].astype('f'),(j,y[j,h]*shape[1]+x[j,h])),shape=(len(i),np.prod(shape)))
def extract(j):
    rows=[]
    parts=[]
    for start in bands:
        v,d,xy=load(j,start)
        W=spatial(xy,d.shape[1:])
        f=W@d.reshape(len(d),-1).T
        sm=uniform_filter1d(np.nan_to_num(f),9,axis=1)
        u=gaussian_filter1d(f,1.15,axis=1,truncate=3)-.5*(np.roll(sm,14,axis=1)+np.roll(sm,-14,axis=1))
        w=np.arange(start,start+225,1.25)
        idx=np.rint((w-v[0])/1.25).astype(int)
        assert min(idx)>=18 and max(idx)<len(v)-18 and np.max(abs(v[idx]-w))<.15
        g=u[:,idx]
        g-=np.nanmedian(g,axis=0)
        s=np.nanmedian(abs(g),axis=0)*1.4826
        invalid=(s<.15*np.nanmedian(s))|(s>5*np.nanmedian(s))|((w>=5778)&(w<=5990))
        g[:,invalid]=np.nan
        h=g/s
        rows.append(dict(j=j,start=start,science=read(cache/f'{j}-{start}.csv')[0]['science'],filtered=hashlib.sha256(h.tobytes()).hexdigest(),valid=np.isfinite(h).mean()))
        parts.append(h)
    print('extracted',j,flush=True)
    return np.hstack(parts),rows
def stack(j):
    with ThreadPoolExecutor(2) as p:out=list(p.map(extract,[j,j+1]))
    save('early.csv' if j==0 else 'later.csv',[r for _,g in out for r in g])
    a,b=[t for t,_ in out]
    d=(a+b)/np.sqrt(np.float32(2))
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d),axis=0))[None,:]
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d),axis=1))[:,None]
    return np.nan_to_num(d),a,b
def propose():
    sites()
    d,_,_=stack(0)
    i,k,m=grid()
    # Compress only the wavelength axis and preserve spatial neighbors.
    from scipy.ndimage import maximum_filter
    hits=[]
    take=m==1
    for j in range(100,4301,40):
        z=np.arange(j-1,min(4302,j+41))*.0002
        ix=indices(z)
        g=d[take].T[ix.clip(0,len(d.T)-1)]
        g[(ix<0)|(ix>=3600)]=0
        for sign in [1,-1]:
            h=np.sort(g*sign,axis=1)[:,-3:]
            vals=np.minimum(h,9).sum(axis=1)
            a,b=np.where((h[:,2]>=4.5)&(h[:,1]>=3.2)&(h[:,0]>=2.2)&(vals>=13))
            for u,v in zip(a,b):
                if u==0 or u==len(z)-1:continue
                hits.append((float(vals[u,v]),sign,i[take][v],k[take][v],round(z[u],5),g[u,:,v]))
    cat,tree=catalog()
    out=[]
    for val,sign,r,c,z,lines in sorted(hits,key=lambda h:(h[0],sum(abs(h[-1]))),reverse=True):
        if any(t['sign']==sign and abs(t['z']-z)<.0015 and np.hypot(r-t['i'],c-t['k'])<3.1 for t in out):continue
        p,q=X[r,c]+70,Y[r,c]+70
        ra,dec=reference().all_pix2world(p,q,0)
        dist,n=tree.query([p,q])
        out.append(dict(id=len(out),i=r,k=c,sign=sign,z=z,ra=float(ra),dec=float(dec),score=val,sep=dist*.4,label=cat[n]['id'],**dict(zip(names,lines))))
    print('proposals',len(out),flush=True)
    if out:save('trials.csv',out)
    else:Path('trials.csv').write_text('id,i,k,sign,z,ra,dec,score,sep,label,'+','.join(names)+'\n')
def lock():
    files=['protocol.md','sweep.py','../grid.py','../search.py','../retrieve.py','sites.csv','early.csv','trials.csv','../../ab/catalog/catalog.csv','../../ab/muse/ne-offsets.csv']
    return ''.join(hashlib.sha256(Path(p).read_bytes()).hexdigest()+'  '+p+'\n' for p in files)
def test():
    assert Path('freeze.sha256').read_text()==lock()
    g,a,b=stack(2)
    lookup={(r,c):n for n,(r,c,_) in enumerate(grid().T)}
    rows=read('trials.csv')
    for t in rows:
        n=lookup[int(t['i']),int(t['k'])]
        sign=int(t['sign'])
        order=np.argsort([-sign*float(t[k]) for k in names])[:3]
        ix=indices(float(t['z']))[order]
        s=sign*g[n,ix]
        v=sign*np.array([a[n,ix],b[n,ix]])
        ok=s.min()>=2 and s.max()>=4 and s.sum()>=10 and np.all(v[:,:2]>0)
        t.update(lines=' '.join(names[q] for q in order),later=' '.join(map(str,s)),visits=' '.join(map(str,v.ravel())),repeat=int(ok))
    if rows:save('results.csv',rows)
    print('repeats',sum(t['repeat'] for t in rows),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='early':
        assert not Path('freeze.sha256').exists()
        propose()
        Path('freeze.sha256').write_text(lock())
    else:test()
