"""Invert individual R peaks to sky tracks and project into all four visits."""
from overlap import *
from scipy.ndimage import maximum_filter
from functools import lru_cache
import warnings
visits=groups['early']+groups['late']
frames={r['name']:wcs(r) for r in records}
@lru_cache(None)
def data(name):
    group='early' if name[2:13] in groups['early'] else 'late'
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
def detector(t,ra,dec,l):
    x,y=frames[t['name']].all_world2pix(ra,dec,0,quiet=True)
    u,v=displacement(x,y,l,axis(t))
    return x+u,y+v
def coarse(t,u,v):
    steps=2.56+np.arange(19)*.03
    u,v,l=np.broadcast_arrays(u[:,None],v[:,None],steps)
    ra,dec=sky(t,u,v,l)
    mask=np.ones(ra.shape,bool)
    for visit in visits:
        n=np.zeros(ra.shape,int)
        for r in select([visit]):
            x,y=detector(r,ra,dec,l)
            n+= (x>-60)&(x<2108)&(y>-60)&(y<2108)
        mask &= n>=2
    return np.where(mask)
lines=dict(strong=1,weak=4960.295/5008.24,Hb=4862.68/5008.24)
def sample(ra,dec,l,visit,line,coverage=False):
    values=[]
    for r in select([visit]):
        x,y=detector(r,ra,dec,l*lines[line])
        ok=(x>=35)&(x<=2012)&(y>=35)&(y<=2012)
        if coverage:
            values.append(ok)
        else:
            z=map_coordinates(data(r['name']),[y,x],order=1)
            values.append(np.where(ok,z,np.nan))
    if coverage:return np.sum(values,axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.where(np.isfinite(values).sum(axis=0)>=2,np.nanmedian(values,axis=0),np.nan)
def examine(t,x,y,l,s):
    ra,dec=sky(t,x,y,l)
    fields=dict(ra=ra,dec=dec,wave=l,sign=s,x=x,y=y)
    def prune(mask):
        for k in fields:fields[k]=fields[k][mask]
        return bool(np.any(mask))
    for i in [1,0]:
        for line in ['strong','weak']:
            v=sample(fields['ra'],fields['dec'],fields['wave'],visits[i],line)*fields['sign']
            fields['RC'[i]+'_'+line]=v
            if not prune(v>=(4 if line=='strong' else 1)):return []
    if not prune(np.maximum(fields['R_weak'],fields['C_weak'])>=2):return []
    for i,visit in enumerate(visits):
        for line in lines:
            n=sample(fields['ra'],fields['dec'],fields['wave'],visit,line,True)
            fields['n'+str(i)+line]=n
            if not prune(n>=2):return []
        if i<2:fields['RC'[i]+'_Hb']=fields['sign']*sample(fields['ra'],fields['dec'],fields['wave'],visit,'Hb')
    fields['score']=sum(fields[k+'_'+line] for k in 'RC' for line in ['strong','weak'])
    return [dict({k:v[i] for k,v in fields.items()},seed=t['name']) for i in range(len(fields['ra']))]
def scan(t):
    d=data(t['name'])
    peaks=np.concatenate([np.argwhere((d*s>=4)&(d*s==maximum_filter(d*s,5))) for s in [1,-1]])
    y,x=peaks.T
    s=np.sign(d[y,x]).astype(int)
    i,j=coarse(t,x,y)
    print(t['name'],len(x),len(i),flush=True)
    rows=[]
    for begin in range(0,len(i),2000):
        a,b=np.broadcast_arrays(i[begin:begin+2000,None],j[begin:begin+2000,None]*30+np.arange(-15,15))
        m=(b>=0)&(b<=540)
        a,b=a[m],b[m]
        if len(a):rows.extend(examine(t,x[a],y[a],2.56+b*.001,s[a]))
    print('raw',len(rows),flush=True)
    return rows
def distinct(rows):
    keep=[]
    for row in sorted(rows,key=lambda r:-r['score']):
        if any(r['sign']==row['sign'] and abs(r['wave']-row['wave'])<=.005 and 3600*np.hypot((r['ra']-row['ra'])*np.cos(np.deg2rad(row['dec'])),r['dec']-row['dec'])<=.25 for r in keep):continue
        keep.append(dict(id=len(keep),**row))
    return keep
if __name__=='__main__':
    rows=[]
    for t in select(visits[:1]):rows.extend(scan(t))
    trials=distinct(rows)
    print('n trials',len(trials))
    if trials:store('trials.csv',trials)
