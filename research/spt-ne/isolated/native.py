from assign import *
from scipy.ndimage import gaussian_filter
from scipy.stats import median_abs_deviation as mad
from scipy.optimize import least_squares
def centerof(r,p):
    return p+2*(np.array([float(r['h']),float(r['i'])])-82)
def cut(w,a,p,t,r=10):
    u,v=centerof(t,p)
    i,h=int(round(v)),int(round(u))
    yy,xx=np.mgrid[-r:r+1,-r:r+1]
    x,y=(xx+h-u)*.2,(yy+i-v)*.2
    assert min(i,h,a.shape[1]-i-1,a.shape[2]-h-1)>=r
    return x,y,a[:,i-r:i+r+1,h-r:h+r+1].astype(float)
def check(w,a,p,t,j):
    x,y,d=cut(w,a,p,t)
    dv=w-float(t['lam'])
    on=abs(dv)<(3.2 if int(t['k'])==0 else 6.3)
    side=(abs(dv)>11)&(abs(dv)<21)
    radius=np.hypot(x,y)
    im=(d[on].sum(0)-np.nanmedian(d[side],axis=0)*on.sum())*1.25
    ok=np.isfinite(im)&(radius<1.4)
    u=im[ok]
    sky=im[(radius>1.25)&(radius<1.95)]
    med=np.nanmedian(sky);noise=mad(sky,scale='normal',nan_policy='omit')
    smooth=gaussian_filter(np.where(np.isfinite(im),im-med,0),1.2)
    peak=(smooth==maximum_filter(smooth,5))&(radius<1.8)&(smooth>0)
    nearest=np.min(radius[peak],initial=2.)
    def res(q):
        h,k,s,f,g,r,b=q
        return (f*np.exp(-.5*((x-h)**2+(y-k)**2)/s**2)+g+r*x+b*y-im)[ok]
    q=least_squares(res,[0.,0.,.36,max(1,np.max(u)-med),med,0,0],bounds=([-1.25,-1.25,.16,0,-np.inf,-np.inf,-np.inf],[1.25,1.25,1.,np.inf,np.inf,np.inf,np.inf]),max_nfev=70)
    h,k,s,f=q.x[:4]
    inn=radius<.62
    raw=np.nansum(im[inn]-med)
    sky0=np.nanmedian(d[:,(radius>1.15)&(radius<1.85)],axis=1)
    vec=np.nansum(d[:,inn]-sky0[:,None],axis=1)
    noise1=mad(vec[(abs(dv)>10)&(abs(dv)<60)],scale='normal',nan_policy='omit')
    amp=(np.nanmean(vec[on])-np.nanmedian(vec[side]))*np.sqrt(on.sum())/max(.001,noise1)
    return dict(id=t['id'],block=j,raw=round(raw,3),height=round(amp,2),nearest=round(nearest,3),dx=round(h,4),dy=round(k,4),sigma=round(s,4),strength=round(f/max(noise,.001),3),bound=int(not q.success or any(q.active_mask)))
def group(b):
    rs=[t for t in read('results.csv') if t['sign']==t['repeat']=='1' and b<=float(t['lam'])<b+225]
    rows=[]
    if rs:
        for j in range(4):
            w,a,p=load(j,b)
            rows.extend(check(w,a,p,t,j) for t in rs)
    print(b,len(rs),flush=True)
    return rows
def rank():
    rows=read('native.csv')
    records=[]
    for t in read('review.csv'):
        d=[r for r in rows if r['id']==t['id']]
        assert len(d)==4
        values=np.array([[float(r[c]) for c in ('raw','height','nearest','dx','dy','sigma','strength','bound')] for r in d])
        f,h,p,x,y,s,z,k=values.T
        distance=np.hypot(x,y)
        n=sum((f>0)&(h>1.5)&(p<.54)&(distance<.52)&(k==0))
        records.append(dict(id=t['id'],near=t['near'],assoc=t['assoc'],lam=t['lam'],blocks=n,raw=round(np.median(f),2),height=round(np.median(h),2),sep=round(np.median(distance),3),sigma=round(np.median(s),3),strength=round(np.median(z),2)))
    save('local.csv',records)
    print(Counter((t['assoc'],t['blocks']>=3) for t in records))
    for q in records:
        if q['id']=='379' or (q['blocks']>=3 and (float(q['near'])>1 or q['assoc']=='0')):print(*q.values())
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('native.csv',[r for v in pool.map(group,bands) for r in v])
    rank()
