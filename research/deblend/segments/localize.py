"""Look for a local maximum at every repeated secondary position without deblending."""
from selectpeaks import *
from collections import defaultdict
from scipy.optimize import least_squares
from testlines import families
import warnings
warnings.filterwarnings('ignore',message='All-NaN slice encountered')
def tasks(key):
    jobs=defaultdict(list)
    for t in read('triage.csv'):
        if t['key']!=key:continue
        row=read(key+'-results.csv')[int(t['trial'])]
        f=t['family']
        lines=families[f][2]
        for label,rest in [('main',3727.42 if f=='O2' else lines[0]),('support',float(row['rest']))]:
            lam=rest*(1+float(t['z']))
            b=min(bands,key=lambda k:abs(k+112.5-lam))
            jobs[b].append((t,label,lam,rest))
    return jobs
def layer(key,j):
    a,b,dir,_,off=field(key)
    result={}
    for start,tasks0 in tasks(key).items():
        path=dir/f'{j}-{start}.npz'
        f=np.load(path)
        d=f['flux']
        assert hashlib.sha256(d.tobytes()).hexdigest()==read(path.with_suffix('.csv'))[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        for t,label,lam,rest in tasks0:
            u=u0+float(t['x'])*5
            v=v0+float(t['y'])*5
            sy,sx=np.mgrid[-12:13,-12:13]
            xi,yi=int(round(u)),int(round(v))
            cut=d[:,yi-12:yi+13,xi-12:xi+13].astype(float)
            dv=f['wave']-lam
            on=abs(dv)<(6.5 if rest==3727.42 else 4)
            sky=(abs(dv)>10)&(abs(dv)<18)
            if cut.shape[1:]!=(25,25) or sky.sum()<5 or on.sum()<5:
                im=np.full((39,39),np.nan)
            else:
                tmap=np.sum(cut[on]-np.nanmedian(cut[sky],axis=0),axis=0)
                y,x=np.mgrid[-19:20,-19:20]*.5
                im=map_coordinates(tmap,[y+12+v-yi,x+12+u-xi],order=1)
            result[t['trial'],label]=im
    print(key,j,len(result),flush=True)
    return result
def locate(im):
    y,x=np.mgrid[-19:20,-19:20]*.1
    dist=np.hypot(x,y)
    work=np.isfinite(im)
    use=work&(dist<1.5)
    if use.sum()<490:return dict(dx='',dy='',r='',amp='',noise='',height='',sigma='',bound=1,dist_peak='',local='')
    smooth=gaussian_filter(np.where(work,im,0),1.3)
    peak=(smooth==maximum_filter(smooth,5)) & (dist<1.55)
    nearest=np.min(dist[peak],initial=2.)
    row,col=np.unravel_index(np.argmax(np.where(use,smooth,-np.inf)),smooth.shape)
    sky=(dist>1.1)&work
    level=np.median(im[sky])
    noise=mad(im[sky],scale='normal')
    def func(q):
        ax,ay,c,h,p,s,r=q
        return (h*np.exp(-.5*((x-ax)**2+(y-ay)**2)/c**2)+p+s*x+r*y-im)[use]
    a,b=x[row,col],y[row,col]
    seed=[a,b,.36,max(1,smooth[row,col]-level),level,0,0]
    lower=[-1.6,-1.6,.2,0,-np.inf,-np.inf,-np.inf]
    upper=[1.6,1.6,.8,np.inf,np.inf,np.inf,np.inf]
    fit=least_squares(func,seed,bounds=(lower,upper),max_nfev=75)
    ax,ay,c,h=fit.x[:4]
    return dict(dx=ax,dy=ay,r=np.hypot(ax,ay),amp=h,noise=noise,height=h/max(noise,1e-6),sigma=c,bound=int(not fit.success or np.any(fit.active_mask)),dist_peak=np.hypot(a,b),local=nearest)
def run(key):
    with ThreadPoolExecutor(2) as pool:res=list(pool.map(lambda j:layer(key,j),range(4)))
    loc=[]
    maps={}
    for group in tasks(key).values():
        for t,label,lam,rest in group:
            a=np.array([r[t['trial'],label] for r in res])
            maps[t['trial'],label]=a
            for name,data in [('early',a[:2]),('late',a[2:]),('all',a)]:
                loc.append(dict(key=key,trial=t['trial'],id=t['id'],line=label,stage=name,rest=rest,lam=lam,**locate(np.mean(data,axis=0))))
    save(key+'-maps.csv',loc)
    return maps
if __name__=='__main__':
    for key in fields:run(key)
