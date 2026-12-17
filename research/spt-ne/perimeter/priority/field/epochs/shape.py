from retrieve_vis import *
import os
from concurrent.futures import ProcessPoolExecutor
here=Path.cwd()
try:
    os.chdir('../..')
    sys.path.insert(0,str(Path.cwd()))
    import joint
finally:os.chdir(here)
def data(oid):
    v=np.load(oid+'.npz')
    d,h=v['d'],fits.Header.fromstring(v['h'].item())
    assert hashlib.sha256(d.tobytes()).hexdigest()==next(t['pixels'] for t in read('stamps.csv') if t['oid']==oid)
    p,q=v['xy']
    x,y=np.rint((p+q)*.5).astype(int)
    return d[y-22:y+23,x-22:x+23].astype(float)*10**((31.4-h['MAGZERO'])/2.5),p-[x,y],q-[x,y]
def batch(t):
    oid=t['mosaic_product_oid']
    im=data(oid)
    joint.image=lambda:im
    joint.cache=here
    out=[]
    for psf in read('psf.csv'):
        ref=dict(index=psf['key'],stamp=psf['stamp'])
        for kind in ['point','exp']:
            out.append(dict(oid=oid,**joint.model(ref,14,kind,1)))
    print(oid,len(out),flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        save('shapes.csv',[r for group in pool.map(batch,[r for r in read('vis.csv') if r['tile_index']=='102021016']) for r in group])
