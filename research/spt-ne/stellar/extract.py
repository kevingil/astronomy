import sys
sys.path.insert(0,'..')
from retrieve import *
from grid import load,center
from search import reference
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore','All-NaN')
def positions():
    peaks=[dict(id=k,role='peak',ra=r['ra'],dec=r['dec']) for k,r in enumerate(read(base/'optical.csv'))]
    cat=fits.getdata(cache/'prior-tractorDR11')
    x,y=reference().all_world2pix(cat['ra'],cat['dec'],0)
    r=np.hypot(x-70,y-70)*.4
    ok=(r>4)&(r<23)&cat['brick_primary']&(cat['type']!='PSF')
    for t in sorted(cat[ok],key=lambda r:-r['flux_r'])[:12]:
        peaks.append(dict(id=t['objid'],role='control',ra=t['ra'],dec=t['dec']))
    return peaks
def one(j):
    targets=positions()
    pos=reference().all_world2pix(np.array([[float(r['ra']),float(r['dec'])] for r in targets]),0)
    mats=[]
    for b in bands:
        v,a,xy=load(j,b)
        yy,xx=np.indices(a.shape[1:])
        if not mats:
            for lim in [(.0,.62),(1.,1.55)]:
                data=[]
                for px,py in (pos-70)*2+xy:
                    r=np.hypot(xx-px,yy-py)*.2
                    data.append(((r>=lim[0])&(r<lim[1])).ravel())
                mats.append(csr_matrix(np.array(data,dtype='f')))
        f=a.reshape(len(a),-1).T
        def project(M):
            n=M@np.isfinite(f).astype('f')
            t=M@np.nan_to_num(f)
            return np.divide(t,n,out=np.full_like(t,np.nan),where=n>.85*np.asarray(M.sum(axis=1)))
        s=project(mats[0])-project(mats[1])
        wave=np.arange(b,b+225,1.25)
        idx=np.searchsorted(v,wave)
        w=(wave-v[idx-1])/(v[idx]-v[idx-1])
        arr=s[:,idx-1]*(1-w)+s[:,idx]*w
        if b==4800:allflux=[]
        allflux.append(arr)
    t=np.hstack(allflux).astype('f')
    np.save(cache/f'abs84-{j}.npy',t)
    print(j,t.shape,np.isfinite(t).mean(),flush=True)
    return dict(j=j,block=blocks[j],sha=hashlib.sha256(t.tobytes()).hexdigest())
if __name__=='__main__':
    save('positions.csv',positions())
    with ThreadPoolExecutor(2) as pool:save('inputs.csv',list(pool.map(one,range(4))))
