from prep import *
from astropy.table import Table
def fetch(t):
    name=t['obs_id']+'_cat.ecsv'
    path=folder/name
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    if not path.exists():
        r=requests.get(url,timeout=120)
        r.raise_for_status()
        assert r.content.startswith(b'# %ECSV')
        path.write_bytes(r.content)
    d=Table.read(path,format='ascii.ecsv')
    c=d['sky_centroid']
    x,y=wcs(records[0]).all_world2pix(c.ra.deg,c.dec.deg,0,quiet=True)
    obj=[dict(name=name,id=int(d['label'][i]),ra=c.ra.deg[i],dec=c.dec.deg[i],x=x[i],y=y[i]) for i in range(len(d))]
    return dict(name=name,url=url,sha=hashlib.sha256(path.read_bytes()).hexdigest(),total=len(d),subset=len(obj)),obj
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:res=list(p.map(fetch,[t for t in table('mast.csv') if '_t002_' in t['obs_id']]))
    store('cameras.csv',[r for r,_ in res])
    store(folder/'catalog.csv',[q for _,lst in res for q in lst])
