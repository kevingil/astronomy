"""Run the frozen northeast protocol at the neighboring pointing."""
import sys,os
from pathlib import Path
base=Path(__file__).resolve().parent
source=base.parent/'spt-ne'
sys.path.insert(1,str(source))
import retrieve
import numpy as np
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor

cache=base.parents[1]/'xrayhunt_runs'/'spt-core'
cache.mkdir(exist_ok=True,parents=True)
center=(62.798511,-48.327225)
from retrieve import read,save,bands

def download():
    sys.path.insert(1,str(base.parent/"ab/catalog"))
    from vis import cut
    tiles=read(base/'../ab/catalog/tiles.csv')
    with ThreadPoolExecutor(3) as pool:
        save(base/'imaging.csv',list(pool.map(lambda t:cut(('SW-'+t['key'],t['url']),sl=430,destination=cache),tiles)))
    for mode,group in [('discover',[0,1]),('validate',[2,3])]:
        with ThreadPoolExecutor(4) as pool:
            save(base/f'{mode}.csv',list(pool.map(retrieve.get,[(j,b) for b in bands for j in group])))

def digest():
    items=[base/n for n in ['run.py','protocol.md','discover.csv','discoveries.csv','retrieve.py']]+[source/n for n in ['retrieve.py','search.py','grid.py','validate.py']]
    return ''.join(sha256(p.read_bytes()).hexdigest()+'  '+os.path.relpath(p,base)+'\n' for p in items)

def setup():
    import grid
    grid.center=center
    grid.offsets=read(base/'../ab/muse/core-offsets.csv')
    import search
    from scipy.spatial import cKDTree
    def catalog():
        cat=[r for r in read(base/'../ab/catalog/catalog.csv') if r['field']=='SW']
        return cat,cKDTree(search.reference().all_world2pix([[float(r['ra']),float(r['dec'])] for r in cat],0))
    search.catalog=catalog

def process():
    import grid,search,validate,time
    validate.digest=digest
    for mode,group in [('discover',[0,1]),('validate',[2,3])]:
        jobs=[(j,b) for b in bands for j in group]
        deadline=time.time()+1500
        while (jobs or not (base/f'{mode}.csv').exists()) and time.time()<deadline:
            for j,b in jobs.copy():
                if (cache/f'{j}-{b}.csv').exists():
                    grid.process(j,b)
                    jobs.remove((j,b))
            time.sleep(2)
        assert not jobs
        if mode=='discover':
            rows=search.tabulate(search.scan(search.stack(0)))
            save(base/'discoveries.csv',rows)
            path=base/'freeze.sha256'
            if not path.exists():
                with path.open('x') as out:
                    out.write(digest())
            assert path.read_text()==digest()
        else:
            validate.validate()

if __name__=='__main__':
    if sys.argv[1]=='download':
        download()
    else:
        setup()
        process()
