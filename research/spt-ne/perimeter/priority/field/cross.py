"""Check both positions against all expert grades and other public classifications."""
from records import *
import zipfile,tarfile
from astropy.coordinates import SkyCoord
fg=SkyCoord(ra,dec,unit='deg')
bg=SkyCoord(62.80337538,-48.31696603,unit='deg')
def tasks():
    yield 'all-grades',19654904,'ECLIPSE_object_catalogue.zip','RA_obj','DEC_obj','MER_object_id'
    yield 'bright',19260200,'lens_table.csv','RA_deg','Dec_deg','ID'
    yield 'gold',23681178,'golden_lens_catalogue.csv','MER_RA','MER_Dec','str-id'
    yield 'mergers',17087034,'Q1_merger_classification.csv','right_ascension','declination','object_id'
def match(job):
    tag,k,name,a,b,i=job
    data=retrieve(k,name)
    if name.endswith('.zip'):
        f=zipfile.ZipFile(io.BytesIO(data))
        data=f.read('ECLIPSE_object_catalogue/ECLIPSE_object_catalogue.csv')
    if tag=='bright':
        # Some CSV rows quote the entire line because the final comment includes commas.
        parts=[s.strip('"').split(',',3)[:3] for s in data.decode().splitlines() if s.strip()]
        assert all(s[0].startswith("EUCL ") for s in parts[1:])
        data='\n'.join(','.join(s) for s in parts).encode()
    targets={t['object_id'] for t in read('labels.csv')}
    x,y,ids,rows=[],[],[],[]
    rdr=csv.DictReader(io.TextIOWrapper(io.BytesIO(data),encoding='utf-8-sig'))
    count=0
    for row in rdr:
        count+=1
        try:p,q=float(row[a]),float(row[b])
        except ValueError:continue
        if not (np.isfinite(p) and np.isfinite(q)):continue
        x.append(p)
        y.append(q)
        ids.append(row[i])
        if tag=='all-grades':rows.append(row)
    coords=SkyCoord(x,y,unit='deg')
    d=coords.separation(fg).arcsec
    e=coords.separation(bg).arcsec
    matches={s for s in ids if s in targets or any(t.replace('-','NEG') in s for t in targets)}
    save(tag+'-near.csv',[dict(id=ids[j],ra=x[j],dec=y[j],fg=d[j],bg=e[j],grade=rows[j]['Expert_Grade'] if rows else '',name=rows[j]['euclj_name'] if rows else '') for j in d.argsort()[:8]])
    m=dict(tag=tag,zenodo=k,name=name,n=count,finite=len(x),nearest=min(d),nearest_bg=min(e),local=sum(d<360),id_hits=len(matches))
    print(m,flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('cross.csv',list(pool.map(match,tasks())))
