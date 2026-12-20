"""Verify adjacent pointings separately using exposure identities."""
import sys,hashlib,json
from pathlib import Path
sys.path.insert(0,'..')
from survey import *
from inventory import requests,make,np,WCS,io,fits
fields={'a':(91.902785,-44.80555),'b':(91.87979,-44.80555)}
gs.a,gs.b=fields['a']
dest=cache.parent/'spt-west'
dest.mkdir(exist_ok=True)
if __name__=='__main__':
    for field,(gs.a,gs.b) in fields.items():
        jobs=sorted([t for t in read('../eso.csv') if t['target_name']=='SPT-CLJ2040-fieldW' and abs(float(t['s_ra'])-gs.a)<.004],key=lambda t:t['t_min'])
        with ThreadPoolExecutor(2) as pool:rows=list(pool.map(probe,jobs))
        save(field+'-spectra.csv',rows)
        ids=[f for t in rows for f in t['raw'].split()]
        print(field,len(rows),len(ids),len(set(ids)),flush=True)
