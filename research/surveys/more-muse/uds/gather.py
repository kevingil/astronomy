"""Run the GS347 retrieval, registration and search tools on the UDS field."""
from pathlib import Path
import sys
sys.path.insert(0,'../../gs347')
sys.path.insert(0,"../../spt-ne")
import inventory
inventory.a,inventory.b=34.23686,-5.24571
import cubes
folder=inventory.cache.parent/'uds-ifu'
folder.mkdir(exist_ok=True)
cubes.folder=folder
import webb
webb.folder=folder
from inventory import read,save,ThreadPoolExecutor
early=[0,1,2]
late=[3,4,5,6]
def getimages():
    jobs=[t for t in read('../uds-mast.csv') if t['instrument_name']=='NIRCAM/IMAGE' and '-o001_' in t['obs_id'] and t['filters'] in ('F115W','F150W','F200W','F356W') and t['dataRights']=='PUBLIC']
    with ThreadPoolExecutor(2) as pool:
        res=list(pool.map(webb.download,jobs))
    save('webb.csv',[r for r,_ in res])
    cat=[r for _,rows in res for r in rows]
    if cat:save('catalog.csv',cat)
def getcubes():
    with ThreadPoolExecutor(3) as pool:
        for stage,group in [('discover',early),('validate',late)]:
            save(stage+'.csv',list(pool.map(cubes.piece,[(j,k) for k in [7050,6300,4800,5550,7800,8550] for j in group])))
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(getimages)
        b=pool.submit(getcubes)
        a.result()
        b.result()
