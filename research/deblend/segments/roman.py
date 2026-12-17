"""Rank the full program 1062 footprint list and retain the closest examples."""
from products import *
from astropy.coordinates import SkyCoord
import re
def run():
    info=next(t for t in read('mast.csv') if t['key']=='roman')
    r=requests.get(info['url'],timeout=70)
    r.raise_for_status()
    d=r.json()
    print(d.get('paging'),d['data'][0],flush=True)
    assert d['status']=='COMPLETE'
    a=SkyCoord(62.80317584,-48.31678627,unit='deg')
    rows=d['data']
    assert len(rows)==int(info['count'])==d['paging']['rowsTotal']
    out=[]
    for t in rows:
        sep=a.separation(SkyCoord(t['s_ra'],t['s_dec'],unit='deg')).deg
        pts=[float(x) for x in re.findall(r'-?\d+(?:\.\d+)?(?:[Ee][-+]?\d+)?',str(t['s_region']))]
        if not pts or len(pts)%2 or 'POLYGON' not in str(t['s_region']).upper():rad=None
        else:
            x,y=np.array(pts).reshape(-1,2).T
            p,q,h=np.deg2rad(y),np.radians(t['s_dec']),np.radians(x-t['s_ra'])
            rad=np.max(np.degrees(2*np.arcsin(np.sqrt(np.sin(.5*(p-q))**2+np.cos(p)*np.cos(q)*np.sin(.5*h)**2))))
        out.append(dict(id=t['obs_id'],ra=t['s_ra'],dec=t['s_dec'],sep=sep,rad=rad,region=t['s_region']))
    save('roman-nearest.csv',sorted(out,key=lambda t:t['sep']-t['rad'])[:8])
    print(min(t['sep'] for t in out),sum(t['rad']==None for t in out),flush=True)
    save('roman-summary.csv',[dict(url=info['url'],sha=hashlib.sha256(r.content).hexdigest(),n=len(out),clearance=min(t['sep']-t['rad'] for t in out),nearest=min(t['sep'] for t in out),max_radius=max([t['rad'] for t in out if t['rad'] is not None],default=''),missing=sum(t['rad']==None for t in out))])
if __name__=='__main__':run()
