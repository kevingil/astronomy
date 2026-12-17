"""Build the local public MUSE observation list and look up overlapping direct images."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'spt-ne'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'gs347'))
import inventory as gs
from inventory import read,save,cache,ThreadPoolExecutor
fields={'uds':('LRDs-UDS',34.23686,-5.24571),'north':('J0100-2017-1546',15.053745,28.0709935)}
def setup(key):
    name,gs.a,gs.b=fields[key]
    return [t for t in read(cache/'prior-eso-multinight') if t['target_name']==name and t['obs_collection']=='MUSE']
def probe(t):
    for i in range(3):
        try:return gs.probe(t)
        except Exception as err:
            print(t['obs_id'],str(err)[:120],flush=True)
            if i==2:raise
if __name__=='__main__':
    for key in fields:
        items=setup(key)
        with ThreadPoolExecutor(3) as pool:
            task=pool.submit(gs.mast)
            rows=sorted(pool.map(probe,items),key=lambda r:float(r['t_min']))
            print(key,[(r['obs_id'],r['scale'],r['valid']) for r in rows],flush=True)
            ids=[k for r in rows for k in r['raw'].split()]
            assert len(ids)==len(set(ids))
            save(key+'-muse.csv',rows)
            task.result()
            for name in ['mast.csv','mast-query.csv']:
                Path(name).replace(key+'-'+name)
