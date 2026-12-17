from testlines import *
from layers import origin
ids=[9,2,22,41,78,85,89,192,291,360]
def grab(j):
    a,b,dir,pref,off=field('NE')
    t=centers('NE')
    pos=np.array([[float(r['x']),float(r['y'])] for r in t])
    target=pos[ids]
    allflux=[]
    for k in bands:
        path=dir/f'{j}-{k}.npz'
        f=np.load(path)
        d=f['flux']
        assert hashlib.sha256(d.tobytes()).hexdigest()==read(path.with_suffix('.csv'))[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        xy=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        y,x=np.indices(d.shape[1:])
        mats=[]
        for idx,(px,py) in zip(ids,target):
            u=(x-xy[0])*.2-px
            v=(y-xy[1])*.2-py
            r=np.hypot(u,v)
            region=r<2.3
            xx,yy=u[region],v[region]
            for sigma in [.30,.43]:
                relative=pos-pos[idx]
                sep=np.hypot(*relative.T)
                arr=[np.exp(-.5*(xx**2+yy**2)/sigma**2),xx**0,xx,yy,xx*yy,xx**2,yy**2]
                for n in np.where((sep>0)&(sep<2.9))[0]:
                    s=sigma*(1.45 if n in [2,9,22] else 1.)
                    arr.append(np.exp(-.5*((xx-relative[n,0])**2+(yy-relative[n,1])**2)/s**2))
                A=np.array(arr)
                weight=np.linalg.solve(A@A.T+.02*np.eye(len(A)),A)[0]
                mats.append((d[:,region].astype('f')@weight))
            mask=r<.53
            outer=(r>.82)&(r<1.2)
            mats.append(d[:,mask].mean(axis=1)-np.nanmedian(d[:,outer],axis=1))
        vv=f['wave']
        parts=np.arange(k,k+225,1.25)
        allflux.append(np.array([np.interp(parts,vv,g) for g in mats]))
    print('done',j,flush=True)
    return np.hstack(allflux).reshape(len(ids),3,-1)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:data=np.array(list(pool.map(grab,range(4))))
    np.savez_compressed(cache/'knots-NE.npz',d=data.astype('f'))
