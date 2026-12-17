"""Check ACT against the newer Legacy release after the SPT near-match."""
import sys
sys.path.insert(0,'../spt-ne')
from retrieve import *
from astropy.coordinates import SkyCoord
from scipy.spatial import cKDTree
url='https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/south/tractor/063/tractor-0635m462.fits'
p=cache/'act-dr11.fits'
if not p.exists():
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    p.write_bytes(r.content)
d=fits.getdata(p)
save('input.csv',[dict(url=url,sha=hashlib.sha256(p.read_bytes()).hexdigest())])
a=SkyCoord(d['ra'],d['dec'],unit='deg')
targets=read('../ab/muse/act-tests.csv')
rows=[]
for t in targets:
    if t['sign']!='1' or t['repeat']!='1':
        continue
    ra,dec=(63.547706,-46.207190) if t['id']=='200' else (float(t['ra']),float(t['dec']))
    sep=a.separation(SkyCoord(ra,dec,unit='deg')).arcsec
    for k in sep.argsort()[:3]:
        rows.append(dict(id=t['id'],ra=ra,dec=dec,sep=round(sep[k],3),objid=d['objid'][k],
                         cat_ra=d['ra'][k],cat_dec=d['dec'][k],primary=d['brick_primary'][k],
                         kind=d['type'][k],mask=d['maskbits'][k]))
save('matches.csv',rows)
