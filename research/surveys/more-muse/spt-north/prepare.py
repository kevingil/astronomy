"""Confirm the northern footprint and six separate MUSE products."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
gs.a,gs.b=65.3263565,-48.7531655
dest=cache.parent/'spt0421n'
dest.mkdir(exist_ok=True)
def select():
    data=[r for r in read('../images.csv') if r['target']=='SPT0421_N']
    prior={r['obs_id'] for r in read('../south/images.csv')}
    shared=[r for r in data if r['obs_id'] in prior and (r['instrument_name']=='NIRCAM/IMAGE' or r['obs_id'].startswith('hst_14252'))]
    assert len(shared)==6
    save('images.csv',shared)
def spectra():
    jobs=sorted([t for t in read('../eso.csv') if t['target_name']=='SPT0421_N' and t['obs_id'].isdigit()],key=lambda t:t['t_min'])
    with ThreadPoolExecutor(3) as pool:out=list(pool.map(probe,jobs))
    ids=[f for t in out for f in t['raw'].split()]
    old={f for t in read('../south/muse.csv') for f in t['raw'].split()}
    assert len(set(ids))==len(ids) and not old.intersection(ids)
    save('muse.csv',out)
if __name__=='__main__':
    select()
    spectra()
