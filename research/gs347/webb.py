"""Fetch public JWST imaging catalogs and identify nearby entries."""
from cubes import *
from astropy.table import Table
from astropy.coordinates import SkyCoord

def download(t):
    name=t['obs_id']+'_cat.ecsv'
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri=mast:JWST/product/'+name
    path=folder/name
    row=dict(name=name,url=url,sha='',count='',error='')
    try:
        if not path.exists():
            r=requests.get(url,timeout=90)
            r.raise_for_status()
            assert r.content.startswith(b'# %ECSV')
            path.write_bytes(r.content)
        row['sha']=hashlib.sha256(path.read_bytes()).hexdigest()
        d=Table.read(path,format='ascii.ecsv')
        print(name,d.colnames[:9],len(d),flush=True)
        c=d['sky_centroid']
        sep=c.separation(SkyCoord(a,b,unit='deg')).arcsec
        rows=[dict(product=name,label=d['label'][k],ra=c.ra.deg[k],dec=c.dec.deg[k],sep=sep[k]) for k in np.where(sep<30)[0]]
        row['count']=len(rows)
        return row,rows
    except Exception as e:
        row['error']=str(e)[:200]
        print(name,row['error'],flush=True)
        return row,[]

if __name__=='__main__':
    jobs=[t for t in read('mast.csv') if t['instrument_name']=='NIRCAM/IMAGE' and t['proposal_id'] in ('1180','1210','5997') and t['filters'] in ('F150W','F200W','F115W') and t['dataRights']=='PUBLIC']
    with ThreadPoolExecutor(2) as p:
        res=list(p.map(download,jobs))
    save('webb.csv',[t for t,_ in res])
    rows=[r for _,rs in res for r in rs]
    if rows:save('catalog.csv',rows)
