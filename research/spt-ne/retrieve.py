"""Retrieve the wider field, preserving the discovery/validation partition."""
from pathlib import Path
import sys, csv, hashlib, io, time
from concurrent.futures import ThreadPoolExecutor
import requests
import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

base = Path(__file__).resolve().parent
cache = base.parents[1] / 'xrayhunt_runs' / 'spt-ne'
cache.mkdir(exist_ok=True, parents=True)
blocks = [4468235, 4468238, 4468241, 4468244]
bands = range(4800,9300,225)

def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))

def save(path, rows):
    with open(path,'w') as f:
        writer = csv.DictWriter(f,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def get(job):
    j, start = job
    t = next(t for t in read(base/'../next/muse.csv') if int(t['obs_id']) == blocks[j])
    dest = cache/f'{j}-{start}.npz'
    meta = dest.with_suffix('.csv')
    if dest.exists() and meta.exists():
        return read(meta)[0]
    params = dict(ID=t['access_url'].split('ID=')[-1], CIRCLE='62.814926 -48.315190 0.0095',
                  BAND=f'{(start-25)*1e-10:.7e} {(start+250)*1e-10:.7e}')
    for attempt in range(3):
        try:
            r = requests.get('https://dataportal.eso.org/dataPortal/soda/sync',params=params,timeout=140)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                h = hd[0].header
                raw = ' '.join(h[k] for k in h if k.startswith('PROV'))
                assert raw and raw == t['raw']
                data = hd['DATA'].data
                w = WCS(hd['DATA'].header)
                assert w.wcs.ctype[2]=='AWAV' and len(data)>=219
                wave = w.spectral.pixel_to_world_values(np.arange(len(data)))*1e10
                row = dict(j=j,block=blocks[j],start=start,date=h['DATE-OBS'],raw=raw,url=r.url,
                           sha256=hashlib.sha256(r.content).hexdigest(),
                           science=hashlib.sha256(data.tobytes()).hexdigest())
                np.savez(dest,flux=data,wave=wave,h=w.celestial.to_header().tostring())
                save(meta,[row])
                print(j,start,data.shape,flush=True)
                return row
        except Exception as e:
            print(j,start,str(e)[:170],flush=True)
            time.sleep(3)
    raise RuntimeError(job)

if __name__ == '__main__':
    mode=sys.argv[1]
    group={'discover':[0,1],'validate':[2,3]}[mode]
    with ThreadPoolExecutor(3) as pool:
        rows=list(pool.map(get,[(j,b) for b in bands for j in group]))
    save(base/f'{mode}.csv',rows)
