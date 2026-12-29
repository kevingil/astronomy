"""Filter each tile once, keeping only its registered grid and auditable hashes."""
from gather import *
import tempfile,grid,align,tiles
grid.axis=np.arange(-28,29)*2
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
warnings.filterwarnings('ignore','All-NaN')

def process(job):
    j,k=job
    name=dest/f'filtered-{j}-{k}'
    if name.with_suffix('.csv').exists():
        return read(name.with_suffix('.csv'))[0]
    f=dest/f'offset-{j}.csv'
    if k==7050 and not f.exists():
        if j==2 and (dest/'diagnose/2-7050.npz').exists():
            previous=align.dest
            align.dest=dest/'diagnose'
            off=align.register(j,32)
            align.dest=previous
        else:
            cubes.piece(job)
            off=align.register(j)
            if off['correlation']<.45 or max(abs(off['dx']),abs(off['dy']))>11.5:
                off=align.register(j,32)
        assert off['correlation']>.45
        save(f,[off])
    off=read(f)[0]
    dx,dy=float(off['dx']),float(off['dy'])
    if max(abs(dx),abs(dy))>11.5:
        ra=gs.a+.2*dx/3600/np.cos(np.deg2rad(gs.b))
        dec=gs.b-.2*dy/3600
        location=cubes.folder/'shift'
        location.mkdir(exist_ok=True)
        row=tiles.piece(job,location,ra,dec)
    else:
        row=cubes.piece(job)
        location=cubes.folder
    with np.load(location/f'{j}-{k}.npz') as d:
        a=d['flux']
        assert hashlib.sha256(a.tobytes()).hexdigest()==row['science']
        v=d['wave']
        w0=WCS(fits.Header.fromstring(d['h'].item()))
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
            with ThreadPoolExecutor(2) as pool:
                rows.extend(pool.map(process,[(j,k) for j in group]))
    save(stage+'-offsets.csv',[read(dest/f'offset-{j}.csv')[0] for j in group])
    save(('discover' if stage=='early' else 'validate')+'.csv',rows)
if __name__=='__main__':
    if sys.argv[1]=="early":work("early",early)
    elif sys.argv[1]=="late":work("late",late)
