from prepare import *
from astropy.table import Table
from astropy.coordinates import SkyCoord
def get():
    url='https://zenodo.org/api/records/13871850'
    p=dest/'alt.json'
    if not p.exists():
        r=requests.get(url,timeout=60)
        r.raise_for_status()
        p.write_bytes(r.content)
    q=json.loads(p.read_bytes())
    t=q['files'][0]
    data=dest/t['key']
    if not data.exists():
        r=requests.get(t['links']['self'],timeout=70)
        r.raise_for_status()
        data.write_bytes(r.content)
    assert len(data.read_bytes())==t['size']
    assert 'md5:'+hashlib.md5(data.read_bytes()).hexdigest()==t['checksum']
    d=Table.read(data)
    save('alt-input.csv',[dict(record=url,url=t['links']['self'],name=t['key'],md5=t['checksum'],sha=hashlib.sha256(data.read_bytes()).hexdigest(),n=len(d))])
    print(d.colnames,len(d))
    return d
if __name__=='__main__':
    d=get()
    c=SkyCoord(d['ra'],d['dec'],unit='deg')
    sep=c.separation(SkyCoord(gs.a,gs.b,unit='deg')).arcsec
    rows=[dict(id=d['id'][i],ra=d['ra'][i],dec=d['dec'][i],z=d['z_ALT'][i],lines=d['n_lines_detected'][i],arcsec=sep[i]) for i in np.argsort(sep) if sep[i]<30]
    print(len(rows),min(sep))
    if rows:save('alt.csv',rows)
