"""Mask compact knots and compare diffuse gas to rotated extractions."""
from track import *
from scipy.spatial import cKDTree
def build(x,y):
    ox,oy=origin('south')
    coords=np.array([[float(r['x'])-ox,float(r['y'])-oy] for r in centers('NE') if float(r['contrast'])>20])
    d=cKDTree(coords).query(np.stack([x,y],axis=-1))[0]
    mats=[]
    info=[]
    for radius in [.75,1.1]:
        for p in range(24):
            theta=np.deg2rad(15+15*p)
            u=-np.sin(theta)*x-np.cos(theta)*y
            v=np.cos(theta)*x-np.sin(theta)*y
            for start in [3,7]:
                m=(abs(v)<1.15)&(u>=start)&(u<start+4)&(d>radius)
                mats.append(m)
                info.append((radius,15*(1+p),start,m.sum()))
    return csr_matrix(np.array(mats,dtype='f').reshape(len(mats),-1)),info
def spectra(j):
    a,b,dir,prefix,off=field('NE')
    x,y=origin('south')
    data={}
    for name in ['O2','Hb','O3','Hg']:
        lam=lines[name]*1.431
        k=min(bands,key=lambda k:abs(k+112.5-lam))
        f=np.load(dir/f'{j}-{k}.npz')
        cube=f['flux']
        assert hashlib.sha256(cube.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        if name=='O2':
            q,u=np.indices(cube.shape[1:])
            mat,info=build((u-u0)*.2-x,(q-v0)*.2-y)
            ref=u0,v0
        assert np.max(abs(np.array(ref)-[u0,v0]))<.01
        v=f['wave']-lam
        keep=abs(v)<28
        h=cube[keep].reshape(keep.sum(),-1).T.astype('f')
        n=mat@np.isfinite(h).astype('f')
        flux=(mat@np.nan_to_num(h))/np.maximum(n,1)
        flux[n<.85*np.asarray(mat.sum(axis=1))]=np.nan
        flux[n<20]=np.nan
        g=np.array([np.interp(samples,v[keep],s) for s in flux]).reshape(2,24,2,-1)
        data[name]=g-np.nanmedian(g,axis=1)[:,None,:,:]
    return data,np.array([n for r,q,p,n in info]).reshape(2,24,2)
def runmask():
    lines['Hg']=4340.47
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(spectra,range(4)))
    rows=[]
    for key,ids in [('first',[0,1]),('later',[2,3])]:
        for name in res[0][0]:
            for p,radius in enumerate([.75,1.1]):
                for k,start in enumerate([3,7]):
                    data=np.nanmean([res[j][0][name][p,:,k] for j in ids],axis=0)
                    v,w,r,area,h,err,l=fit(data[0],name)
                    g=profile([-60,-155][k],1.95,1.3,name)
                    amp=data@np.linalg.pinv(np.stack([g,samples,samples**0],axis=1))[0]
                    count=[res[j][1][p,0,k] for j in ids]
                    rows.append(dict(group=key,line=name,mask=radius,start=start,spaxels=min(count),velocity=v,width=w,ratio=r,area=area,peak_mad=h,contrast=amp[0],rank=1+sum(amp[1:]>amp[0]),tested=np.isfinite(amp).sum()))
    save('masked.csv',rows)
if __name__=='__main__':runmask()
