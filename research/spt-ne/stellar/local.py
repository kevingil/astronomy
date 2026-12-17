from filtering import *
from grid import offsets
import matplotlib.pyplot as plt
p=positions()[83]
ra,dec=float(p['ra']),float(p['dec'])
o=positions()[100]
dx=(ra-float(o['ra']))*3600*np.cos(np.deg2rad(dec))
dy=(float(o['dec'])-dec)*3600
def load_patch(j):
    part=[]
    for b in (4800,5025,5250,5475,5700,5925):
        f=cache/f'{j}-{b}.npz'
        z=np.load(f)
        a=z['flux']
        assert hashlib.sha256(a.tobytes()).hexdigest()==read(f.with_suffix('.csv'))[0]['science']
        w=WCS(fits.Header.fromstring(z['h'].item()))
        u,v=w.all_world2pix(ra,dec,0)-np.array([float(offsets[j][q]) for q in ['dx','dy']])
        x=np.arange(int(u)-18,int(u)+19)
        y=np.arange(int(v)-18,int(v)+19)
        l=z['wave']
        sel=(l>=b)&(l<b+225)
        part.append((l[sel],a[:,y[:,None],x][sel].astype(float)))
    return np.concatenate([r[0] for r in part]),np.concatenate([r[1] for r in part]),*np.meshgrid((x-u)*.2,(y-v)*.2)
if __name__=='__main__':
    def save_one(j):
        v,d,x,y=load_patch(j)
        np.savez_compressed(cache/f'star83-{j}.npz',v=v,d=d.astype('f'),x=x,y=y)
        print(j,len(v),dx,dy,flush=True)
    with ThreadPoolExecutor(2) as pool:list(pool.map(save_one,range(4)))
