"""Cross-check positional registration and estimate tested area."""
from grid import load,offsets,base,cache,bands,np,center,read,sys
from retrieve import save
sys.path.insert(0,str(base/'../ab/muse'))
from shared import anchor
from astropy.wcs import WCS
from astropy.io import fits
import warnings

def check(j):
    ims=[]
    for b in [6150,7050,7500]:
        _,a,xy=load(j,b)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            ims.append(np.nanmedian(a[::5],axis=0))
    w=WCS(fits.Header.fromstring(np.load(cache/f'{j}-7050.npz')['h'].item()))
    registration=anchor(np.nanmean(ims,axis=0),w,'ne')
    delta=.2*np.hypot(*[registration[k]-float(offsets[j][k]) for k in ['dx','dy']])
    return dict(j=j,**registration,delta_arcsec=delta)

if __name__=='__main__':
    group={'discover':[0,1],'validate':[2,3]}[sys.argv[1]]
    save(base/f'{sys.argv[1]}-offsets.csv',[check(j) for j in group])
