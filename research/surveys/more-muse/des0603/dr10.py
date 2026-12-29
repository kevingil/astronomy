from prepare import *
from astropy.coordinates import SkyCoord
def get(brick):
    url='https://portal.nersc.gov/cfs/cosmo/data/legacysurvey/dr10/south/tractor/'+brick[:3]+'/tractor-'+brick+'.fits'
    r=requests.get(url,timeout=90)
    r.raise_for_status()
    d=fits.getdata(io.BytesIO(r.content))
    a=SkyCoord(d['ra'],d['dec'],unit='deg')
    sep=a.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
    rows=[dict(ra=d['ra'][k],dec=d['dec'][k],product=brick,label=d['objid'][k],primary=d['brick_primary'][k],kind=d['type'][k],sep=sep[k]) for k in sep.argsort() if sep[k]<45]
    print(brick,len(rows),sum(t['primary'] for t in rows))
    return dict(brick=brick,url=url,sha=hashlib.sha256(r.content).hexdigest()),rows
if __name__=="__main__":
    meta,rows=get('0910m360')
    save('dr10.csv',[meta])
    for r in rows:r.update(dist=np.hypot((90.98990-r['ra'])*3600*np.cos(np.deg2rad(gs.b)),(-35.97093-r['dec'])*3600))
    save('dr10-objects.csv',sorted(rows,key=lambda r:r['dist']))
