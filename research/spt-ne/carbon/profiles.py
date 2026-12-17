"""Compare the native carbon candidates with a broad single peak at any intermediate wavelength."""
from find import *
sys.path.append('../../spt-ne')
from fit import extract
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
def load():
    rows=[t for t in read('results.csv') if t['repeat']=='1']
    out=[]
    for b in uv.bands:
        jobs=[]
        for t in rows:
            for tag,k in [('pair',.5*(int(t['k'])+float(t['other']))),('extra',int(t['channel']))]:
                center=4800+1.25*k
                if b<=center<b+225:jobs.append((t,tag,center))
        if not jobs:continue
        for j in range(4):
            v,a,xy=uv.grid.load(j,b)
            for t,tag,center in jobs:
                cx,cy=xy+[2*(int(t['x'])-70),2*(int(t['y'])-70)]
                y,x=np.indices(a.shape[1:])
                use=abs(v-center)<22
                f=extract(v[use],a[use],(x-cx)*.2,(y-cy)*.2,0,0)
                for l,m in zip(v[use],f):
                    out.append(dict(id=t['id'],kind=tag,block=j,wave=l,value=m))
        print(b,len(jobs),flush=True)
    if out:save('raw.csv',out)
def compare(x,y,sep):
    edge=abs(x)>10
    scale=mad(y[edge],scale='normal')
    y=(y-np.median(y[edge]))/max(1.e-6,scale)
    def line(m,s):return np.exp(-.5*((x-m)/s)**2)
    def one(p):
        c,t,u,s,h=p
        return c+t*x+h*line(u,s)-y
    def pair(p):
        c,t,u,s,h,q=p
        return c+t*x+h*line(u-sep/2,s)+q*line(u+sep/2,s)-y
    h=max(np.max(y[abs(x)<6]),1.)
    a=min((least_squares(one,[0,0,c,2,h],bounds=([-np.inf,-np.inf,-7,.8,0],[np.inf,np.inf,7,8,np.inf])) for c in [-sep/2,0,sep/2]),key=lambda r:r.cost)
    b=least_squares(pair,[0,0,0,1.5,h,h],bounds=([-np.inf,-np.inf,-1.6,.8,0,0],[np.inf,np.inf,1.6,3,np.inf,np.inf]))
    return dict(delta=2*(a.cost-b.cost),single_center=a.x[2],single_width=a.x[3],offset=b.x[2],width=b.x[3],blue=b.x[4],red=b.x[5])
def fitall():
    from collections import defaultdict
    spectra=defaultdict(list)
    for q in read('raw.csv'):
        spectra[q['id'],q['kind'],int(q['block'])].append((float(q['wave']),float(q['value'])))
    out=[]
    for r in read('results.csv'):
        if r['repeat']!='1':continue
        k=float(r['k'])
        sep=1.25*(float(r['other'])-k)
        midpoint=4800+1.25*k+sep/2
        for stage,group in [('early',[0,1]),('late',[2,3])]:
            def stack(label,center):
                samples=[np.array(spectra[r['id'],label,j]).T for j in group]
                x=np.arange(-16,17)*1.25
                y=np.mean([np.interp(x,m-center,f) for m,f in samples],axis=0)*int(r['sign'])
                return x,y
            x,y=stack('pair',midpoint)
            u,v=stack('extra',4800+1.25*float(r['channel']))
            ok=np.isfinite(y)
            sky=v[(abs(u)>7)&np.isfinite(v)]
            aux=(np.mean(v[abs(u)<1.5])-np.median(sky))/mad(sky,scale='normal') if len(sky)>4 else np.nan
            if ok.sum()<25 or not np.all(ok[abs(x)<8]):continue
            fit=compare(x[ok],y[ok],sep)
            out.append(dict(id=r['id'],sign=r['sign'],stage=stage,sep=r['sep'],wave=midpoint,aux=aux,**fit))
    if out:save('profiles.csv',out)
if __name__=='__main__':
    if not Path('raw.csv').exists():load()
    if Path('raw.csv').exists():fitall()
