from gather import *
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
import xml.etree.ElementTree as ET
def links(t):
    r=requests.get('https://almascience.eso.org/datalink/sync',params={'ID':t['obs_id']},timeout=65)
    r.raise_for_status()
    rows=[dict(query=r.url,url=i[1].text,size=i[8].text) for i in ET.fromstring(r.content).findall('.//{*}TR') if i[1].text and '.fits' in i[1].text]
    return rows
def alma():
    import csv
    q="SELECT proposal_id,obs_id,target_name,s_ra,s_dec,s_fov,frequency,frequency_support,spatial_resolution,member_ous_uid,t_exptime,obs_release_date,qa2_passed FROM ivoa.obscore WHERE member_ous_uid='uid://A001/X362b/Xdff' AND science_observation='T'"
    r=requests.get('https://almascience.eso.org/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',QUERY=q,FORMAT='csv'),timeout=60)
    r.raise_for_status()
    rows=list(csv.DictReader(r.text.splitlines()))
    save('alma-obs.csv',rows)
    with ThreadPoolExecutor(2) as pool:out=[t for group in pool.map(links,rows) for t in group]
    if out:save('alma.csv',out)
    print('ALMA',len(out))
def legacy():
    t=fits.getdata(dest.parent/'des0603/opt2-brickdef')
    m=(t.RA1<alpha+.015)&(t.RA2>alpha-.015)&(t.DEC1<delta+.012)&(t.DEC2>delta-.012)
    out=[get(b) for b in t.BRICKNAME[m]]
    save('legacy.csv',[t for t,_ in out])
    rows=[r for _,group in out for r in group if r['primary']]
    if rows:save('tractor.csv',rows)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(alma)
        legacy()
        a.result()
