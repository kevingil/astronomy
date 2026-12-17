from area import *
from scipy.ndimage import maximum_filter
from functools import lru_cache
import warnings
frames={r['name']:wcs(r) for r in records}
@lru_cache(None)
def data(name):
    group=next(t['band'] for t in records if t['name']==name)
    row=next(t for t in table(group+'.csv') if t['name']==name)
    d=np.load(folder/(name+'.npy'))
    assert hashlib.sha256(d.tobytes()).hexdigest()==row['filtered']
    return d.astype('f')
def sky(t,u,v,l):
    x,y=u,v
    for i in range(6):
        a,b=displacement(x,y,l,axis(t))
        x,y=u-a,v-b
    return frames[t['name']].all_pix2world(x,y,0)
windows=[('F300M','F410M',2990,3140),('F335M','F410M',3210,3250),('F335M','F460M',3440,3490)]
ratio=dict(strong=1.,weak=4960.295/5008.24,Hb=4862.68/5008.24,Ha=6564.61/5008.24)
def sample(a,b,l,band,k,line,count=False):
    vals=[]
    for r in pick(band,k):
        x,y=frames[r['name']].all_world2pix(a,b,0,quiet=True)
        m=(x>=0)&(y>=0)&(x<=2047)&(y<=2047)
        v=np.full(len(a),np.nan,dtype='f')
        if m.any():
            u,w=displacement(x[m],y[m],l[m]*ratio[line],axis(r))
            u+=x[m];w+=y[m]
            ok=(u>=35)&(u<=2012)&(w>=35)&(w<=2012)
            scores=1 if count else map_coordinates(data(r['name']),[w,u],order=1)
            v[m]=np.where(ok,scores,np.nan)
        vals.append(v)
    n=np.isfinite(vals).sum(axis=0)
    if count:return n
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.where(n>=2,np.nanmedian(vals,axis=0),np.nan)
def measure(t,x,y,l,s,ha):
    a,b=sky(t,x,y,l)
    band=t['band']
    f=dict(ra=a,dec=b,wave=l,sign=s,x=x,y=y)
    def coords():return f['ra'],f['dec'],f['wave']
    def keep(m):
        for k in f:f[k]=f[k][m]
        return bool(m.any())
    u,v=frames[t['name']].all_world2pix(a,b,0,quiet=True)
    if not keep(inside(t,u,v,l)):return []
    for k in 'CR':
        for line in ['strong','weak']:
            z=sample(*coords(),band,k,line)*f['sign']
            f[k+'_'+line]=z
            if not keep(z>=(3.5 if line=='strong' else 1)):return []
    if not keep(np.maximum(f['R_weak'],f['C_weak'])>=1.8):return []
    for k in 'RC':
        n=sample(*coords(),ha,k,'Ha',True)
        f[k+'_Ha_n']=n
        if not keep(n>=2):return []
        f[k+'_Hb']=sample(*coords(),band,k,'Hb')*f['sign']
    f['score']=sum(f[k+'_'+line] for k in 'RC' for line in ['strong','weak'])
    return [dict({k:v[i] for k,v in f.items()},seed=t['name'],oxygen=band,hydrogen=ha) for i in range(len(f['ra']))]
def collect(t,ha,lo,hi):
    d=data(t['name'])
    y,x=np.concatenate([np.argwhere((d*s>=4)&(d*s==maximum_filter(d*s,5))) for s in [1,-1]]).T
    s=np.sign(d[y,x]).astype(int)
    grid=np.arange(lo,hi+1)/1000.
    rows=[]
    for start in range(0,len(x),400):
        idx,l=np.broadcast_arrays(np.arange(start,min(start+400,len(x)))[:,None],grid)
        idx=idx.ravel()
        rows.extend(measure(t,x[idx],y[idx],l.ravel(),s[idx],ha))
    print(t['name'],lo,len(x),len(rows),flush=True)
    return rows
def distinct(rows):
    keep=[]
    for row in sorted(rows,key=lambda r:-r['score']):
        if any(r['sign']==row['sign'] and abs(r['wave']-row['wave'])<=.005 and 3600*np.hypot((r['ra']-row['ra'])*np.cos(np.deg2rad(row['dec'])),r['dec']-row['dec'])<=.25 for r in keep):continue
        keep.append(dict(id=len(keep),**row))
    return keep
if __name__=='__main__':
    rows=[]
    for band,ha,lo,hi in windows:
        for t in pick(band,'R'):rows.extend(collect(t,ha,lo,hi))
    out=distinct(rows)
    print('trials',len(out))
    if out:store('trials.csv',out)
