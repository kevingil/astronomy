"""Test the north-south pair at z~0.409 on native spatial and spectral pixels."""
from localize import *
def region(j,k,lam,half=19):
    a,b,root,_,off=field('NE')
    start=min(bands,key=lambda c:abs(c+112.5-lam))
    path=root/f'{j}-{start}.npz'
    f=np.load(path)
    d=f['flux']
    assert hashlib.sha256(d.tobytes()).hexdigest()==read(path.with_suffix('.csv'))[0]['science']
    w=WCS(fits.Header.fromstring(f['h'].item()))
    center=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
    pos=read('NE-positions.csv')[k]
    u,v=center+np.array([float(pos[c]) for c in ['x','y']])*5
    y,x=np.mgrid[:d.shape[1],:d.shape[2]]
    ok=np.hypot(x-u,y-v-(2 if k==60 else 0))<8
    sel=abs(f['wave']-lam)<half
    return (x[ok]-u)*.2,(y[ok]-v)*.2,f['wave'][sel],d[sel][:,ok].astype(float)
def solve(j,line,rest,z):
    lam=rest*(1+z)
    x,y,w,d=region(j,60,lam)
    assert np.isfinite(d).all() and len(w)>23
    blank=(abs(w-lam)>10)
    bg=np.column_stack([w-lam,np.ones(len(w))])
    sub=d-bg@np.linalg.lstsq(bg[blank],d[blank],rcond=None)[0]
    im=sub[abs(w-lam)<(6.5 if line=='O2' else 4)].sum(0)
    def single(q):
        u,v,s,t,r,h,c,g,b=q
        xx,yy=(x-u)/s,(y-v)/t
        return h*np.exp(-.5*(xx**2+yy**2-2*r*xx*yy)/(1-r*r))+c+g*x+b*y-im
    fit=least_squares(single,[.05,.19,.4,.45,0,max(im),0,0,0],bounds=([-.7,-.6,.15,.15,-.8,0,-np.inf,-np.inf,-np.inf],[.7,1.4,.9,.9,.8,np.inf,np.inf,np.inf,np.inf]))
    out=[]
    for sigma in np.arange(.25,.525,.025):
        a=np.stack([np.exp(-.5*(x*x+(y-c)**2)/sigma**2) for c in (0,.8)]+[x**0,x,y],axis=1)
        spec=np.linalg.lstsq(a,sub.T,rcond=None)[0]
        res=np.sum((a@np.linalg.lstsq(a,im,rcond=None)[0]-im)**2)
        vals=[]
        for s in spec[:2]:
            def model(q):
                dv,sig,h,r=q
                def profile(l):
                    return np.exp(-.5*((w-l*(1+z)*(1+dv/299792.458))/sig)**2)
                return h*(profile(3726.032)+r*profile(3728.815) if line=='O2' else profile(rest))-s
            q=least_squares(model,[0,1.6,max(1,max(s)),1.2],bounds=([-170,.85,0,.35],[170,3.6,np.inf,1.55]))
            vals.extend([q.x[0],q.x[1],q.x[2]/np.std(s[blank]),int(np.any(q.active_mask[:3]))])
        out.append(dict(j=j,line=line,z=z,sigma=round(sigma,3),centerx=fit.x[0],centery=fit.x[1],sx=fit.x[2],sy=fit.x[3],ratio=res/(2*fit.cost),vs=vals[0],ss=vals[1],hs=vals[2],bs=vals[3],vn=vals[4],sn=vals[5],hn=vals[6],bn=vals[7],delta=vals[4]-vals[0]))
    return out
def runpair():
    out=[]
    for j in range(4):
        for line,rest in [('O3',5006.84),('O3b',4958.91),('O2',3727.42),('Ha',6562.8),('Hb',4861.33)]:
            q=solve(j,line,rest,.409)
            out.extend(q)
            t=min(q,key=lambda r:r['ratio'])
            print(j,line,*(round(t[k],2) for k in ['centerx','centery','sx','sy','sigma','ratio','vs','vn','hs','hn','delta']))
    save('pair.csv',out)
if __name__=='__main__':runpair()
