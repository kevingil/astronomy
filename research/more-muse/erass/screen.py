from gather import early,late,dest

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
from resident import step,alpha,delta,relative,targets
w.wcs.crval=[alpha,delta]
w.wcs.cdelt=[-step/3600,step/3600]
tree=cKDTree(w.all_world2pix([[float(r['ra']),float(r['dec'])] for r in cat],0))
x=x*step/2
y=y*step/2
mask=np.zeros(x.shape,bool)
for key in ['A','B']:
    u,v=relative(*targets[key])
    mask|=np.hypot(x-u,y-v)<.43
def make(j,rows):
    from resident import data
    return data[j]
def run(stage):
    group=early if stage=='early' else late
    rows=read('discover.csv' if stage=='early' else 'validate.csv')
    cubes=[make(j,rows) for j in group]
    d=sum(cubes)/np.sqrt(np.float32(len(cubes)))
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d),axis=(1,2)))[:,None,None]
    d/=np.maximum(1,1.4826*np.nanmedian(abs(d[::4]),axis=0))
    d=np.nan_to_num(d)
    d[:,mask]=0
    if stage=='early':
        search.x,search.y=x/.2,y/.2
        search.reference=lambda:w
        search.catalog=lambda:([dict(survey=r['product'],id=r['label']) for r in cat],tree)
        rows=search.tabulate(search.scan(d))
        for row in rows:row["sep"]=round(row["sep"]*step/.4,4)
        if rows:save('trials.csv',rows)
        else:Path('trials.csv').write_text('id,sign,i,j,ra,dec,radius,z,score,sep,survey,neighbor,OII,Hb,weak,OIII,Ha,NII\n')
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
    if trials:save('tests.csv',trials)
    else:Path('tests.csv').write_text(Path('trials.csv').read_text().strip()+',validation,individual,repeat\n')
    return trials

