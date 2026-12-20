"""Check the southwestern J0100 pointing and public images."""
from pathlib import Path
import sys,json,hashlib
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
gs.a,gs.b=15.032643,28.054751
dest=cache.parent/'j0100-south'
dest.mkdir(exist_ok=True)
def select():
    data=[r for r in read('../images.csv') if r['target']=='J0100-15157-16221']
    save("images.csv",[r for r in data if r["instrument_name"]=="NIRCAM/IMAGE"])
def spectra():
    jobs=sorted([t for t in read('../eso.csv') if t['target_name']=='J0100-15157-16221' and t['obs_id'].isdigit()],key=lambda t:t['t_min'])
    with ThreadPoolExecutor(3) as pool:out=list(pool.map(probe,jobs))
    ids=[f for t in out for f in t['raw'].split()]
    old={f for t in read('../north-muse.csv') for f in t['raw'].split()}
    assert len(set(ids))==len(ids) and not old.intersection(ids)
    save('muse.csv',out)
if __name__=='__main__':
    select()
    spectra()
