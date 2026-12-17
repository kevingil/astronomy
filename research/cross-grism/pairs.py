"""Enumerate same-filter orthogonal groups within 20 arcsec at target level."""
from inventory import *
from astropy.coordinates import SkyCoord
import astropy.units as u
def select():
    targets=[r for r in read('observations.csv') if '-o' in r['obs_id'] and '_t' in r['obs_id'] and r['s_ra'] and r['s_dec']]
    def coord(q):return SkyCoord(float(q['s_ra']),float(q['s_dec']),unit='deg')
    c=SkyCoord([float(t['s_ra']) for t in targets],[float(t['s_dec']) for t in targets],unit='deg')
    out=[]
    for t in targets:
        if not t['filters'].endswith(';GRISMC'):continue
        for other,dist in zip(targets,coord(t).separation(c)):
            if dist.arcsec>20 or other['filters']!=t['filters'][:-1]+'R':continue
            a,b=sorted((t,other),key=lambda r:float(r['t_min']))
            out.append(dict(target=t['target_name'],other=other['target_name'],band=t['filters'].split(';')[0],
                ra=t['s_ra'],dec=t['s_dec'],sep=dist.arcsec,c=t['obsid'],r=other['obsid'],col=t['obs_id'],row=other['obs_id'],
                gap=float(b['t_min'])-float(a['t_max']),shorter=min(float(q['t_exptime']) for q in [a,b])))
    out.sort(key=lambda q:-q['shorter'])
    print(len(targets),len(out))
    save('pairs.csv',out)
def products(target):
    ids=sorted(set(r[k] for r in read('pairs.csv') for k in ['c','r'] if r['target']==target))
    rows=[]
    log=[]
    for i in ids:
        q=dict(service='Mast.Caom.Products',params=dict(obsid=i),format='json',pagesize=5000,page=1)
        res=requests.get('https://mast.stsci.edu/api/v0/invoke',params={'request':json.dumps(q)},timeout=110)
        res.raise_for_status()
        d=res.json()
        assert d['status']=='COMPLETE' and d['paging']['pagesFiltered']==1
        log.append(dict(obsid=i,url=res.url,sha=hashlib.sha256(res.content).hexdigest(),total=len(d['data'])))
        for t in d['data']:
            if t['productFilename'].endswith(('_bsub.fits','_cal.fits','_x1d.fits')):
                rows.append(dict(obsid=i,**{k:t[k] for k in ['productFilename','description','size','dataURI']}))
    print(target,len(rows))
    save(target+'-query.csv',log)
    save(target+'-products.csv',rows)
if __name__=='__main__':
    select()
    for name in sys.argv[1:]:products(name)
