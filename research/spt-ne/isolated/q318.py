from native import *
from companions import vacuum,specweights
from scipy.sparse import csr_matrix
from grid import fits,WCS
t=read('results.csv')[318]
assert t['id']=='318'
dx,dy=-.16,-.04
ras=float(t['ra'])-dx/3600/np.cos(np.radians(float(t['dec'])))
decs=float(t['dec'])+dy/3600
def sky():
    qr=[]
    for r in read(epochs/'q1-field.csv'):
        X=(ras-float(r['ALPHA_J2000']))*np.cos(np.radians(decs))*3600;Y=(float(r['DELTA_J2000'])-decs)*3600
        if np.hypot(X,Y)<3:qr.append(dict(dither=r['dither'],id=r['NUMBER'],flags=r['FLAGS'],snr=r['SNR_WIN'],mag=r['MAG_AUTO'],west=X,north=Y,sep=np.hypot(X,Y)))
    return qr
def weights(p,shape):
    u,v=centerof(t,p)+[dx*5,dy*5]
    y,x=np.mgrid[-7:8,-7:8]
    r=np.mgrid[-11:12,-11:12].reshape(2,-1).T
    r=r[(np.linalg.norm(r,axis=1)>=2)&(np.linalg.norm(r,axis=1)<=11)]
    pts=np.vstack([[0,0],r])*7
    pts=pts[(u+pts[:,0]>9)&(u+pts[:,0]<shape[1]-9)&(v+pts[:,1]>9)&(v+pts[:,1]<shape[0]-9)]
    assert (pts[0]==0).all()
    xx=x+round(u);yy=y+round(v)
    a,b=(xx-u)*.2,(yy-v)*.2
    keep=np.hypot(a,b)<1.4
    A=np.stack([np.exp(-.5*(a*a+b*b)/.35**2),a*0+1,a,b])[:,keep]
    c=np.linalg.pinv(A.T)[0]*2*np.pi*1.75**2
    indices=(yy*shape[1]+xx)[keep]+(pts[:,0]+pts[:,1]*shape[1])[:,None]
    return pts,csr_matrix((np.tile(c,len(pts)),indices.ravel(),np.arange(len(pts)+1)*len(c)),shape=(len(pts),np.prod(shape)))
def extract():
    data=[]
    for j in range(4):
        block=[]
        for b in bands:
            w,d,p=load(j,b)
            pts,W=weights(p,d.shape[1:])
            if not block and j==0:ref=pts
            if not np.array_equal(ref,pts):
                idx={tuple(q):i for i,q in enumerate(pts)}
                good=np.array([tuple(q) in idx for q in ref])
                take=[idx[tuple(q)] for q in ref[good]]
            else:good=np.ones(len(ref),bool);take=np.arange(len(ref))
            sel=(w>b-.6)&(w<b+225-.6)
            assert sel.sum()==180
            a=(W@d[sel].reshape(180,-1).T)
            out=np.full((len(ref)+1,180),np.nan)
            out[0]=w[sel]
            out[1:][good]=a[take]
            block.append(out)
        data.append(np.concatenate(block,axis=1))
        print(j,len(ref),np.isfinite(data[-1][1]).mean(),flush=True)
    return np.stack(data)
def peaks(d):
    w=d[:,0].mean(0)
    out=[]
    for tag,q in [('early',slice(0,2)),('late',slice(2,4)),('all',slice(0,4))]:
        f=np.nanmean(d[q,1:],0)
        a=gaussian_filter1d(f,1.05,axis=1)-gaussian_filter1d(f,7,axis=1)
        score=(a[0]-np.nanmedian(a[1:],axis=0))/mad(a[1:],scale='normal',axis=0,nan_policy='omit')
        ok=(w<5770)|(w>6000)
        for i in np.argsort(np.nan_to_num(score,nan=-999)*ok)[::-1]:
            if score[i]<3:break
            if not np.isfinite(score[i]) or any(abs(t['air']-w[i])<5 and t['group']==tag for t in out):continue
            out.append(dict(group=tag,air=round(w[i],3),contrast=round(score[i],3)))
            if sum(t['group']==tag for t in out)>=20:break
    return out
if __name__=='__main__':
    print(ras,decs,sky(),flush=True)
    save('q318-sky.csv',sky())
    d=extract()
    np.savez_compressed('q318-spec.npz',flux=d[:,1].astype('f'),start=d[:,0,0])
    save('q318-peaks.csv',peaks(d))
