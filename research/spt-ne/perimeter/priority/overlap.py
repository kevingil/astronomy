from survey import *
import urllib.parse as up
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from pathlib import Path
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
z=.32047
transitions={'Hb':4861.33,'weak':4958.91,'OIII':5006.84,'Ha':6562.8}
offsets=read('../../../ab/muse/core-offsets.csv')
west,north=offset(62.80337538,-48.31696603)
def predict():
    data=[]
    before={k for t in read('../../discover.csv')+read('../../validate.csv') for k in t['raw'].split()}
    for j in range(4):
        t=read(cache.parent/'spt-core'/f'{j}-6600.csv')[0]
        raw=t['raw'].split()
        assert raw and before.isdisjoint(raw)
        before.update(raw)
        url=up.urlsplit(t['url'])
        param=dict(up.parse_qsl(url.query))
        for line,rest in transitions.items():
            lam=rest*(1+z)
            param.update(CIRCLE=f'{ra} {dec} 0.0011',BAND=f'{(lam-25)*1.e-10:.9e} {(lam+25)*1.e-10:.9e}')
            data.append(dict(j=j,block=t['block'],raw=t['raw'],date=t['date'],line=line,air=lam,url=up.urlunsplit(url._replace(query=up.urlencode(param)))))
    save('predicted.csv',data)
def fit(q,wave,d,x,y):
    a=wave-float(q['air'])
    on=abs(a)<=4
    off=(abs(a)>10)&(abs(a)<20)
    assert on.sum()>=5 and off.sum()>=12
    r=np.hypot(x,y)
    t=np.hypot(x-west,y-north)
    valid=np.isfinite(d[on|off]).all(axis=0)
    area=np.pi*3**2
    fa=(valid&(r<.6)).sum()/area
    fb=(valid&(t<.6)).sum()/area
    q.update(fg=fa,bg=fb)
    if min(fa,fb)<.85:return
    m=(r<.6)&valid
    f=d[:,m].sum(axis=1)
    if not np.all(np.isfinite(f[abs(a)<20])):return
    rms=mad(f[off],scale='normal')
    def err(p):
        u,s,h,b,c=p
        return (b+c*a+h*np.exp(-.5*((a-u)/s)**2)-f)[abs(a)<20]
    p=least_squares(err,[0.,1.5,max(1.,np.ptp(f[on])),np.median(f[off]),0],bounds=([-4,.7,0,-np.inf,-np.inf],[4,5,np.inf,np.inf,np.inf]))
    u,s,h,b,c=p.x
    sel=valid&((r<1.3)|(t<1.3))
    A=d[:,sel]
    flux=1.25*(A[on].sum(axis=0)-A[off].mean(axis=0)*on.sum())
    def loss(p):
        dx,dy,width,height,base,l,k=p
        return base+l*x[sel]+k*y[sel]+height*np.exp(-.5*((x[sel]-dx)**2+(y[sel]-dy)**2)/width**2)-flux
    m=least_squares(loss,[0,0,.38,np.ptp(flux),0,0,0],bounds=([-1.4,-1.4,.2,0,-np.inf,-np.inf,-np.inf],[1.4,1.4,.75,np.inf,np.inf,np.inf,np.inf]))
    dx,dy,sig=m.x[:3]
    q.update(z=z+u/transitions[q['line']],height=h/rms,area=h*s*np.sqrt(2*np.pi),dx=dx,dy=dy,width=sig,sep=np.hypot(dx,dy),rival=np.hypot(dx-west,dy-north))
def get(t):
    j=int(t['j'])
    q={**t,**dict.fromkeys('status sha unit fraction fg bg z height area dx dy width sep rival error'.split(),'')}
    try:
        r=requests.get(t['url'],timeout=75)
        q.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        with fits.open(io.BytesIO(r.content)) as hd:
            hdr=hd[0].header
            assert ' '.join(hdr[k] for k in hdr if k.startswith('PROV'))==t['raw']
            d=hd['DATA'].data
            w=WCS(hd['DATA'].header)
            assert w.wcs.ctype[2]=='AWAV'
            v=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
            q.update(unit=hd['DATA'].header['BUNIT'],fraction=np.isfinite(d).mean())
            x0,y0=w.celestial.all_world2pix(ra,dec,0)-np.array([float(offsets[j][k]) for k in ['dx','dy']])
            y,x=np.indices(d.shape[1:])
            fit(q,v,d.astype(float),.2*(x-x0),.2*(y-y0))
    except Exception as e:q['error']=str(e)[:156] or type(e).__name__
    print(j,q['line'],q['status'],q['fg'],q['z'],q['sep'],q['error'][:36],flush=True)
    return q
if __name__=='__main__':
    paths=['overlap.md','overlap.py','predicted.csv','../../../ab/muse/core-offsets.csv']
    lock=Path('predictions.sha256')
    if not lock.exists():predict()
    digest=''.join(hashlib.sha256(Path(n).read_bytes()).hexdigest()+'  '+n+'\n' for n in paths)
    if not lock.exists():lock.write_text(digest)
    assert lock.read_text()==digest
    with ThreadPoolExecutor(3) as pool:save('overlap.csv',list(pool.map(get,read('predicted.csv'))))
