"""Exploratory refiltering for a discovery shift at the registration bound."""
from screen import *
import screen,stream,tempfile
from gather import cubes,gs
def correct(k):
    p=dest/f'wide-{k}'
    if p.with_suffix('.csv').exists():return read(p.with_suffix('.csv'))[0]
    row=cubes.piece((0,k))
    assert row['science']==next(r['science'] for r in read('discover.csv') if r['j']=='0' and int(r['start'])==k)
    with np.load(cubes.folder/f'0-{k}.npz') as d:
        a=d['flux']
        v=d['wave']
        w0=WCS(fits.Header.fromstring(d['h'].item()))
    off=read('wide.csv')[0]
    xy=np.array(w0.all_world2pix(gs.a,gs.b,0))-[float(off['dx']),float(off['dy'])]
    assert min(xy)>56 and max(xy)<87
    ix=np.rint((np.arange(k,k+750,1.25)-v[0])/1.25).astype(int)
    g=grid.filter_cube(a.astype('f'),xy)[ix]
    out=dict(row,grid=hashlib.sha256(g.tobytes()).hexdigest())
    np.save(p,g)
    save(p.with_suffix('.csv'),[out])
    return out
def revised(j,rows):
    if j!=0:return make(j,rows)
    parts=[np.load(dest/f'wide-{k}.npy') for k in starts]
    assert [hashlib.sha256(t.tobytes()).hexdigest() for t in parts]==[r['grid'] for r in read('revised.csv')]
    d=np.concatenate(parts)
    d[783:953]=np.nan
    return d
if __name__=='__main__':
    rows=[]
    for k in starts:
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            cubes.folder=Path(temp)
            rows.append(correct(k))
    save('revised.csv',rows)
    screen.make=revised
    screen.save=lambda path,rows:save('revised-'+path,rows)
    screen.read=lambda path:read('revised-'+path if path=='trials.csv' else path)
    print(run('early'))
    if Path('revised-trials.csv').exists() and Path('validate.csv').exists():print(run('late'))
