from prepare import *
from astropy.coordinates import SkyCoord
def get(brick):
    url='https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr11/south/tractor/'+brick[:3]+'/tractor-'+brick+'.fits'
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    d=fits.getdata(io.BytesIO(r.content))
    a=SkyCoord(d['ra'],d['dec'],unit='deg')
    sep=a.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
    rows=[dict(ra=d['ra'][k],dec=d['dec'][k],product=brick,label=d['objid'][k],primary=d['brick_primary'][k],kind=d['type'][k],sep=sep[k]) for k in sep.argsort() if sep[k]<45]
    print(brick,len(rows),sum(t['primary'] for t in rows))
    return dict(brick=brick,url=url,sha=hashlib.sha256(r.content).hexdigest()),rows
if __name__=='__main__':
    out=[get(brick) for brick in sys.argv[1:]]
    save('tractor.csv',[t for t,_ in out])
    rows=[r for _,group in out for r in group if r['primary']]
    if rows:save('catalog.csv',rows)
