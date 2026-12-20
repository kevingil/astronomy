"""Targeted public archive checks. Write bulky inputs to a scratch directory."""
import csv, hashlib, json, os, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[2]
TEMP=Path(os.environ.get('TEN_CACHE','/dev/shm/ten'))
TEMP.mkdir(parents=True,exist_ok=True)
def read(p):
    with p.open() as f: return list(csv.DictReader(f))
keys=['ACT 192','E0489','E0525 B','BOSS1244 SW peak 6','AT 2024qfm field peak 14','J0148 7382.5 Å','H in SN Nancy field','F15-031','F13-027','J0100 southwest 7421 Å']
positions={r['name']:(float(r['ra']),float(r['dec'])) for r in read(ROOT/'confirmation.csv')}
xids=[3,4,7,8]
def events():
    for i,field in [(3,0),(4,2)]:
        for l in (ROOT/f'xray/pilot-field{field}.txt').read_text().splitlines():
            obs,file,sha,_=l.split()
            yield i,obs,file,sha
    for t in read(ROOT/'xray/visits.csv'):
        if t['id'] in keys: yield keys.index(t['id']),t['obsid'],'',''

def jobs():
    for i,k in enumerate(keys):
        a,b=positions[k]
        q=dict(service='Mast.Caom.Cone',params=dict(ra=a,dec=b,radius=.0006),format='json',pagesize=10000,page=1)
        yield f'mast{i}', 'https://mast.stsci.edu/api/v0/invoke',dict(request=json.dumps(q))
        sql=f"""SELECT obs_id,obs_collection,instrument_name,dataproduct_type,obs_release_date,em_min,em_max,t_exptime,access_url FROM ivoa.obscore WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),s_region) AND dataproduct_type IN ('spectrum','cube')"""
        yield f'eso{i}', 'https://archive.eso.org/tap_obs/sync',dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=sql)
    for i,obs,file,sha in events():
        u=f'https://heasarc.gsfc.nasa.gov/FTP/chandra/data/byobsid/{obs[-1]}/{obs}/primary/'
        yield obs,u+file,None

def fetch(job):
    name,url,p=job
    out=TEMP/name
    if out.exists():return
    try:
        r=requests.get(url,params=p,timeout=70)
        if name.isdigit() and url.endswith('/') and r.ok:
            file=re.search(r'acisf\d+N\d+_evt2.fits.gz',r.text)
            if file:r=requests.get(url+file.group(),timeout=80)
        print(name,r.status_code,len(r.content),r.content[:32],flush=True)
        if r.ok:
            if name.isdigit() and not r.content.startswith((b'SIMPLE',b'\x1f\x8b')):return
            if b'QUERY_STATUS' in r.content[:500] and b'ERROR' in r.content[:500]:return
            out.write_bytes(r.content)
            (TEMP/(name+'.url')).write_text(r.url)
    except Exception as e:print(name,str(e)[:110],flush=True)

if __name__=='__main__':
    with ThreadPoolExecutor(5) as pool:list(pool.map(fetch,jobs()))
