"""Filter each tile once, keeping only its registered grid and auditable hashes."""
from gather import *
import tempfile,grid,align
grid.axis=np.arange(-28,29)*2
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
warnings.filterwarnings('ignore','All-NaN')

def process(job):
    j,k=job
    name=dest/f'filtered-{j}-{k}'
    if name.with_suffix('.csv').exists():
        return read(name.with_suffix('.csv'))[0]
    row=cubes.piece(job)
    with np.load(cubes.folder/f'{j}-{k}.npz') as d:
        a=d['flux']
        assert hashlib.sha256(a.tobytes()).hexdigest()==row['science']
        v=d['wave']
        w0=WCS(fits.Header.fromstring(d['h'].item()))
    f=dest/f'offset-{j}.csv'
    if k==7050:
        off=align.register(j)
        assert off['correlation']>.22 and max(abs(off['dx']),abs(off['dy']))<13.99
        save(f,[off])
    off=read(f)[0]
    xy=np.array(w0.all_world2pix(gs.a,gs.b,0))-[float(off['dx']),float(off['dy'])]
    assert min(xy)>56 and max(xy)<87
    ix=np.rint((np.arange(k,k+750,1.25)-v[0])/1.25).astype(int)
    assert ix.min()>=18 and ix.max()<len(v)-18
    g=grid.filter_cube(a.astype('f'),xy)[ix]
    out=dict(row,grid=hashlib.sha256(g.tobytes()).hexdigest())
    np.save(name,g)
    save(name.with_suffix('.csv'),[out])
    return out

def work(stage,group):
    rows=[]
    for k in [7050,6300,4800,5550,7800,8550]:
        with tempfile.TemporaryDirectory(dir=dest) as temp:
            cubes.folder=Path(temp)
            if k==7050:
                for path in dest.glob('*.fits.npz'):
                    (cubes.folder/path.name).symlink_to(path)
                align.dest=cubes.folder
            with ThreadPoolExecutor(3) as pool:
                rows.extend(pool.map(process,[(j,k) for j in group]))
    save(stage+'-offsets.csv',[read(dest/f'offset-{j}.csv')[0] for j in group])
    save(('discover' if stage=='early' else 'validate')+'.csv',rows)
if __name__=='__main__':
    work('early',early)
    work('late',late)
