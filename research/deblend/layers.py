"""Continuum-subtracted native spectral layers reprojected for follow-up."""
from maps import *
from scipy.ndimage import gaussian_filter
import warnings
warnings.filterwarnings('ignore','Mean of empty')
tasks={'disk':(1,.26225,['Ha','N2','Hb','O3','S1','S2']),'south':(9,.431,['O2','Hb','O3','O3b','Ne3','He2','Hd'])}
lines={'Ha':6562.80,'Hb':4861.33,'O3':5006.84,'N2':6583.45,'S1':6716.44,'S2':6730.82,'O2':3727.42,'O3b':4958.91,'Ne3':3868.76,'He2':4685.68,'Hd':4101.74}
def origin(tag):
    t=centers('NE')[tasks[tag][0]]
    return float(t['x']),float(t['y'])
def coords(tag):
    y,x=np.mgrid[-26:27,-26:27]*.2
    if tag=='south':y-=2.8
    return x,y
def extract_one(j):
    a,b,dir,prefix,off=field('NE')
    jobs={}
    for tag,(idx,z,names) in tasks.items():
        for name in names:
            lam=lines[name]*(1+z)
            k=min(bands,key=lambda k:abs(k+112.5-lam))
            jobs.setdefault(k,[]).append((tag,name,lam))
    values={}
    for k,group in jobs.items():
        f=np.load(dir/f'{j}-{k}.npz')
        cube=f['flux']
        assert hashlib.sha256(cube.tobytes()).hexdigest()==read(dir/f'{j}-{k}.csv')[0]['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        u0,v0=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        for tag,name,lam in group:
            dx,dy=origin(tag)
            x,y=coords(tag)
            wave=f['wave']-lam
            sel=abs(wave)<23
            v=wave[sel]
            u=u0+(dx+x)/.2
            q=v0+(dy+y)/.2
            data=np.array([map_coordinates(m,[q,u],order=1) for m in cube[sel]],dtype='f')
            grid=np.arange(-20,20.01,1.25)
            ix=np.searchsorted(v,grid)
            assert min(ix)>0 and max(ix)<len(v)
            frac=((grid-v[ix-1])/(v[ix]-v[ix-1]))[:,None,None]
            out=data[ix-1]*(1-frac)+data[ix]*frac
            if name in ('Ha','N2','S1','S2'):
                side={'Ha':[-10,14],'N2':[-14,14],'S1':[-15,7.5],'S2':[-7.5,15]}[name]
                ok=(abs(grid-side[0])<2.6)|(abs(grid-side[1])<2.6)
            else:ok=(abs(grid)>=13.75)
            bg=np.median(out[ok],axis=0)
            values[tag+'_'+name]=(out-bg).astype('f')
    return values
def run():
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(extract_one,range(4)))
    for tag,(_,z,names) in tasks.items():
        for name in names:
            arr=np.array([t[tag+'_'+name] for t in out])
            np.savez_compressed(cache/f'layer-{tag}-{name}.npz',data=arr[:,8:25])
def raw(tag,name):
    return np.load(cache/f'layer-{tag}-{name}.npz')['data']
if __name__=='__main__':run()
