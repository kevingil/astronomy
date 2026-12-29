from pipeline import *
from astropy.coordinates import SkyCoord
import astropy.units as u
def cross(t):
    url='https://mast.stsci.edu/api/v0.1/Download/file?uri='+t['dataURI']
    r=requests.get(url,headers={'Range':'bytes=0-2879'},timeout=90)
    r.raise_for_status()
    n=int(r.headers['Content-Range'].split('/')[-1])
    print(t['productFilename'],n,flush=True)
    buf=io.BytesIO()
    chunks=[]
    for start in range(0,n,16777216):
        raw,q=part(t,start,min(16777216,n-start),keep=False)
        buf.write(raw)
        chunks.append(q)
    buf.seek(0)
    q=table('trials.csv')[3]
    loc=SkyCoord(float(q['ra']),float(q['dec']),unit='deg')
    near=[]
    with fits.open(buf,memmap=False) as h:
        for i,ext in enumerate(h):
            if ext.name!='EXTRACT1D':continue
            d=ext.data
            valid=np.isfinite(d['SOURCE_RA'])&np.isfinite(d['SOURCE_DEC'])
            ids=set(map(int,d['SOURCE_ID']))
            subset=[t for t in table('catalog.csv' if '6036' in t['productFilename'] else 'second-cat.csv') if int(t['id']) in ids and ('f444w' in t['name'] or 'f410m' in t['name'])]
            coords=SkyCoord([float(t['ra']) for t in subset],[float(t['dec']) for t in subset],unit='deg')
            sep=loc.separation(coords).arcsec
            j=int(np.argmin(sep))
            near.append(dict(name=t['productFilename'],ext=i,count=len(d),finite=valid.sum(),matched_subset=len(subset),nearest=subset[j]['id'],ra=subset[j]['ra'],dec=subset[j]['dec'],sep=sep[j],within_02=int(np.sum(sep<.2)),within_08=int(np.sum(sep<.8)),ids=' '.join(map(str,sorted(ids)))))
    assert near
    print(near[0]["nearest"],flush=True)
    return chunks,near
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:results=list(p.map(cross,jobs))
    store('extracted-inputs.csv',[q for rows,_ in results for q in rows])
    store('extracted.csv',[q for _,rows in results for q in rows])
