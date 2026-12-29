"""Build two separated sets of MUSE blocks with six further blocks in reserve."""
from inventory_leda import *
import cubes
cubes.folder=dest
early=[0,3,4,5]
late=[10,11,12]
reserve=[1,2,6,7,8,9]
def fetch():
    with ThreadPoolExecutor(3) as pool:
        for name,group in [('discover',early),('validate',late)]:
            rows=pool.map(cubes.piece,[(j,k) for k in [7050,6300,4800,5550,7800,8550] for j in group])
            save(name+'.csv',list(rows))
if __name__=='__main__':fetch()
