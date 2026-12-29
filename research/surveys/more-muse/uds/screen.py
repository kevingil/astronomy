from gather import early,late
from cubes import *
import grid,search
from astropy.table import Table
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.stats import median_abs_deviation as mad
import warnings
warnings.filterwarnings('ignore','All-NaN')
N=28
grid.axis=np.arange(-N,N+1)*2
y,x=np.meshgrid(grid.axis,grid.axis,indexing='ij')
w=WCS(naxis=2)
w.wcs.crpix=[N+1,N+1]
w.wcs.crval=[a,b]
w.wcs.cdelt=[-.4/3600,.4/3600]
w.wcs.ctype=['RA---TAN','DEC--TAN']
cat=read('catalog.csv')
tree=cKDTree(w.all_world2pix([[float(r['ra']),float(r['dec'])] for r in cat],0))
def load(j,k):
    d=np.load(folder/f'{j}-{k}.npz')
    data=d['flux']
    assert hashlib.sha256(data.tobytes()).hexdigest()==read(folder/f'{j}-{k}.csv')[0]['science']
    return d['wave'],data.astype('f'),WCS(fits.Header.fromstring(d['h'].item()))
def align(j):
    _,m,w0=load(j,7050)
    cont=np.nanmedian(m[::4],axis=0)
    im=gaussian_filter(np.nan_to_num(cont),1.2)
    im-=gaussian_filter(im,5)
    yy,xx=np.where((maximum_filter(im,9)==im)&(im>4*mad(im.ravel(),scale='normal')))
    peaks=[]
    for i,l in zip(yy,xx):
        if min(i,l,143-i,143-l)<6:continue
        yy0,xx0=np.mgrid[-3:4,-3:4]
        z=im[i+yy0,l+xx0]
        wt=np.maximum(z-np.median(z),0)
        peaks.append([l+np.average(xx0,weights=wt),i+np.average(yy0,weights=wt)])
    d=Table.read(folder/'jw01837-o001_t001_nircam_clear-f115w_cat.ecsv',format='ascii.ecsv')
    c=d['sky_centroid']
    q=np.array(w0.all_world2pix(c.ra.deg,c.dec.deg,0)).T
    p=np.array(peaks)
    r=q[np.all((q>0)&(q<143),axis=1)]
    diff=(r[:,None,:]-p[None,:,:]).reshape(-1,2)
    diff=diff[np.linalg.norm(diff,axis=1)<12]
    counts=cKDTree(diff).query_ball_point(diff,1.,return_length=True)
    off=diff[counts.argmax()]
    for _ in range(3):
        dist,idx=cKDTree(r).query(p+off)
        ok=dist<1.2
        off=np.median(r[idx[ok]]-p[ok],axis=0)
    print(j,len(p),ok.sum(),off,np.median(dist[ok]),flush=True)
    assert ok.sum()>=5
    return dict(j=j,n=len(p),matches=ok.sum(),dx=off[0],dy=off[1],median_pixel_error=np.median(dist[ok]))

def make(j,off):
    parts=[]
    for k in starts:
        v,d,w0=load(j,k)
        xy=np.array(w0.all_world2pix(a,b,0))-[off['dx'],off['dy']]
        ix=np.rint((np.arange(k,k+750,1.25)-v[0])/1.25).astype(int)
        assert ix.min()>=18 and ix.max()<len(v)-18
        parts.append(grid.filter_cube(d,xy)[ix])
    cube=np.concatenate(parts)
    cube[783:953]=np.nan
    return cube

def run(stage):
    group=early if stage=='early' else late
    offsets=[align(j) for j in group]
    save(stage+'-offsets.csv',offsets)
    cubes=[make(r['j'],r) for r in offsets]
    d=sum(cubes)/np.sqrt(np.float32(len(cubes)))
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d),axis=(1,2)))[:,None,None]
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d[::4]),axis=0))
    d=np.nan_to_num(d)
    d[:,np.hypot(x,y)<15]=0
    if stage=='early':
        search.x,search.y=x,y
        search.reference=lambda:w
        search.catalog=lambda:([dict(survey=r['product'],id=r['label']) for r in cat],tree)
        rows=search.tabulate(search.scan(d))
        assert len(rows)>0
        save('trials.csv',rows)
        return rows
    trials=read('trials.csv')
    for t in trials:
        i,j,s=(int(t[k]) for k in ('i','j','sign'))
        order=np.argsort([-s*float(t[k]) for k in search.names])[:3]
        ix=search.indices(float(t['z']))[order]
        val=s*d[ix,i,j]
        by_block=s*np.array([c[ix,i,j] for c in cubes])
        ok=val.min()>=2 and val.max()>=4 and np.all(by_block[:,:2]>0)
        t.update(validation=' '.join('%.2f'%v for v in val),
                 individual=' '.join('%.2f'%v for v in by_block.ravel()),repeat=int(ok))
    save('tests.csv',trials)
    return trials

def digest():
    return ''.join(hashlib.sha256(Path(f).read_bytes()).hexdigest()+'  '+f+'\n' for f in
       ['protocol.md','screen.py','gather.py','../../gs347/inventory.py','../../gs347/cubes.py','muse.csv','trials.csv','discover.csv','catalog.csv','early-offsets.csv','../../spt-ne/search.py','../../spt-ne/grid.py'])
if __name__=='__main__':
    if sys.argv[1]=='early':
        out=run('early')
        with open('freeze.sha256','x') as h:h.write(digest())
    else:
        assert digest()==Path('freeze.sha256').read_text()
        out=run('late')
    print(len(out))
