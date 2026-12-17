"""Match the released Q1 strong lens sample by identifier and spherical separation."""
from archives import *
import numpy as np
from astropy.coordinates import SkyCoord
from collections import Counter
def index(key):
    u=f'https://zenodo.org/api/records/{key}'
    r=requests.get(u,timeout=40)
    r.raise_for_status()
    d=r.json()
    data=[dict(doi=d['doi'],url=r.url,sha=hashlib.sha256(r.content).hexdigest(),name=t['key'],size=t['size'],checksum=t['checksum'],download=t['links']['self']) for t in d['files']]
    save(f'zen-{key}.csv',data)
    return data
def lens():
    file=next(t for t in index(15003116) if t['name']=='q1_discovery_engine_lens_catalog.csv')
    r=requests.get(file['download'],timeout=45)
    r.raise_for_status()
    assert 'md5:'+hashlib.md5(r.content).hexdigest()==file['checksum'] and len(r.content)==int(file['size'])
    data=list(csv.DictReader(io.StringIO(r.text)))
    id0=read('merq1.csv')[0]['object_id']
    coords=SkyCoord([float(t['right_ascension']) for t in data],[float(t['declination']) for t in data],unit='deg')
    a=SkyCoord(ra,dec,unit='deg').separation(coords).arcsec
    for k,t in enumerate(data):t['sep']=a[k]
    print('sample',len(data),Counter(t['grade'] for t in data),sum(t['object_id']==id0 for t in data),min(a),sum(t['tile_index']=='102021016' for t in data))
    save('lenses.csv',sorted(data,key=lambda t:t['sep'])[:10])
    save('lens-counts.csv',[dict(subset=s,n=len(q),nearest=min(t['sep'] for t in q),tile=sum(t['tile_index']=='102021016' for t in q),same_id=sum(t['object_id']==id0 for t in q)) for s in sorted({t['subset'] for t in data}) if (q:=[t for t in data if t['subset']==s])])
if __name__=='__main__':
    lens()
    index(15002907)
