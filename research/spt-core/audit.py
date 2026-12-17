"""Check astrometry on the wider area of the central pointing."""
import run
run.setup()
from grid import load,cache,np,base,offsets,read
from retrieve import save,fits,WCS
import sys,warnings
sys.path.insert(0,str(base.parent/'ab/muse'))
from shared import anchor
warnings.filterwarnings('ignore',category=RuntimeWarning)
out=[]
for j in range(4):
    ims=[]
    for b in [6150,7050,7500]:
        _,a,xy=load(j,b)
        ims.append(np.nanmedian(a[::5],axis=0))
    w=WCS(fits.Header.fromstring(np.load(cache/f'{j}-7050.npz')['h'].item()))
    registration=anchor(np.nanmean(ims,axis=0),w,'core')
    delta=.2*np.hypot(*[registration[k]-float(offsets[j][k]) for k in ['dx','dy']])
    out.append(dict(j=j,**registration,delta_arcsec=delta))
save(base/'offsets.csv',out)
