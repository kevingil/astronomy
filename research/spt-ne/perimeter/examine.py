from sweep import *
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.signal import find_peaks
from retrieve import fits,WCS
def areas():
    # Reference cutouts centered on the two groups.
    q=read('results.csv')
    return [(idx,float(q[idx]['ra']),float(q[idx]['dec'])) for idx in [0,2]]
def counterparts():
    dr=fits.getdata(cache/'prior-tractorDR11')
    vis,h=fits.getdata(cache/'VIS.fits',header=True)
    f=gaussian_filter(vis,1)-gaussian_filter(vis,6)
    y,x=np.where((f==maximum_filter(f,7))&(f>4*mad(f.ravel(),scale='normal')))
    w=WCS(h)
    ra,dec=w.all_pix2world(x,y,0)
    out=[]
    for k,u,v in areas():
        for survey,r,d,id in [('VIS',ra,dec,np.arange(len(x))),('DR11',dr['ra'],dr['dec'],dr['objid'])]:
            a=(u-r)*np.cos(np.deg2rad(v))*3600
            b=(d-v)*3600
            for n in np.where(np.hypot(a,b)<5)[0]:
                out.append(dict(area=k,survey=survey,id=id[n],ra=r[n],dec=d[n],west=a[n],north=b[n],distance=np.hypot(a[n],b[n]),contrast=f[y[n],x[n]]/mad(f.ravel(),scale='normal') if survey=='VIS' else ''))
    save('neighbors.csv',sorted(out,key=lambda r:(r['area'],r['distance'])))
def one(j):
    t=read('results.csv')
    ids=[0,2,5,6,11,15,17]
    cols=[]
    for b in bands:
        v,d,xy=load(j,b)
        if b==4800:
            y,x=np.indices(d.shape[1:])
            wt=[]
            for i in ids:
                row=t[i]
                u=xy[0]+2*(int(row['k'])-82)
                h=xy[1]+2*(int(row['i'])-82)
                r=np.hypot(x-u,y-h)*.2
                wt.extend([r<.6,(r>.8)&(r<1.15)])
            W=csr_matrix(np.array(wt,dtype='f').reshape(-1,x.size))
            W=W.multiply(1/np.array(W.sum(axis=1)))
        g=W@d.reshape(len(d),-1).T
        z=np.arange(b,b+225,1.25)
        cols.append(np.array([np.interp(z,v,s) for s in g]))
    print(j,flush=True)
    return np.hstack(cols).reshape(len(ids),2,-1)
if __name__=='__main__':
    counterparts()
    with ThreadPoolExecutor(2) as pool:d=np.array(list(pool.map(one,range(4))))
    np.savez_compressed(cache/'perimeter.npz',d=d)
