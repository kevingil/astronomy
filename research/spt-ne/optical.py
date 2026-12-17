"""Exploratory continuum-first search for overlooked Euclid peaks."""
from search import *
from retrieve import fits
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

def select():
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    m=gaussian_filter(m,.85)-gaussian_filter(m,4.)
    v=(m==maximum_filter(m,7))&(m>.002)
    i,j=np.where(v)
    ra,dec=WCS(h).all_pix2world(j,i,0)
    px,py=reference().all_world2pix(ra,dec,0)
    c,t=catalog()
    dist=t.query(np.c_[px,py])[0]*.4
    a=fits.getdata(cache/'prior-tractorDR11')
    dr11=cKDTree(np.array(reference().all_world2pix(a['ra'],a['dec'],0)).T)
    d=dr11.query(np.c_[px,py])[0]*.4
    ok=(np.minimum(dist,d)>.75)&(px>1)&(px<139)&(py>1)&(py<139)
    return [dict(ra=round(ra[k],8),dec=round(dec[k],8),i=round(py[k]),j=round(px[k]),
                 residual=round(m[i[k],j[k]],6),nearest=round(min(dist[k],d[k]),3))
            for k in np.where(ok)[0]]

def pick(candidates):
    a=stack(0)
    s=np.array([a[:,r['i'],r['j']] for r in candidates])
    del a
    out=[]
    transitions=np.array([3727.42,3868.76,4101.74,4340.47,4861.33,4958.91,5006.84,6562.8,6583.45])
    zg=np.arange(.02,1.132,.0002)
    ix=np.rint(((1+zg[:,None])*transitions-4800)/1.25).astype(int)
    for obj,f in zip(candidates,s):
        for sign in [1,-1]:
            sl=np.where((ix>=0)&(ix<len(f)),sign*f[ix.clip(0,len(f)-1)],0.)
            order=np.argsort(sl,axis=1)[:,-3:]
            top=np.take_along_axis(sl,order,axis=1)
            score=np.minimum(top,7).sum(axis=1)
            ok=(top[:,0]>1.8)&(top[:,1]>2.7)&(top[:,2]>4)
            score[~ok]=0
            for n in np.where((score>=11.5)&(score==maximum_filter(score,9)))[0]:
                out.append(dict(**obj,sign=sign,z=round(zg[n],5),score=round(score[n],2),
                    lines=' '.join(map(str,transitions[order[n]])),discovery=' '.join('%.2f'%v for v in top[n]),
                    channels=' '.join(map(str,ix[n,order[n]]))))
    return out

def check(rows):
    a=stack(2)
    for r in rows:
        u=r['sign']*a[list(map(int,r['channels'].split())),r['i'],r['j']]
        r.update(validation=' '.join('%.2f'%v for v in u),passed=int(u.min()>2 and u.max()>4))
        if r['passed']:print(r)
    save(base/'optical-test.csv',rows)

if __name__=='__main__':
    a=select()
    save(base/'optical.csv',a)
    print('positions',len(a),flush=True)
    rows=pick(a)
    print('trials',len(rows),flush=True)
    if rows:
        save(base/'optical-trials.csv',rows)
        check(rows)
