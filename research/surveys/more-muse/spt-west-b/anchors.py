"""Nearest match for each primary DR11 source in each overlapping catalog."""
from gather import *
from astropy.coordinates import SkyCoord
from scipy.stats import median_abs_deviation as mad
refs=[t for t in read('catalog.csv') if float(t['sep'])<20]
r=SkyCoord([float(t['ra']) for t in refs],[float(t['dec']) for t in refs],unit='deg')
out=[]
space=read('space.csv')
for f in sorted({q['product'] for q in space}):
    sources=[t for t in space if t['product']==f]
    c=SkyCoord([float(t['ra']) for t in sources],[float(t['dec']) for t in sources],unit='deg')
    idx,d,_=r.match_to_catalog_sky(c)
    east,north=r.spherical_offsets_to(c[idx])
    keep=d.arcsec<.4
    print(f,sum(keep),np.round([np.median(east.arcsec[keep]),np.median(north.arcsec[keep]),np.median(d.arcsec[keep])],3))
    for j,t in enumerate(refs):out.append(dict(dr11=t['label'],product=f,label=sources[idx[j]]['label'],east=east.arcsec[j],north=north.arcsec[j],sep=d.arcsec[j]))
save('anchors.csv',out)
