import sys
sys.path[:0]=['..','../..','../../../..']
from visits import *
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
def select():
    obs=[r for r in read('../labels.csv') if r['reduction']=='deep_visits']
    assert len(obs)==10
    return obs
def targets():
    ids=','.join(r['object_id'] for r in select())
    for tag,q in [('cutouts',f"SELECT TOP 30 * FROM dr1.mer_cutouts_deep_visits WHERE object_id IN ({ids})"),('mosaics','SELECT TOP 4 * FROM dr1.mosaic_product'),('downloads','SELECT TOP 2 * FROM dr1.basic_download_data'),('stacks','SELECT TOP 2 * FROM dr1.observation_stack')]:
        yield tag,tap(eas,q)
    yield 'artifacts',tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT TOP 500 uri,contentLength FROM euclid.artifact_euclid_dr1 WHERE uri LIKE 'ibe/data/euclid/dr1/MER/102021016/VIS/%'")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('inventory.csv',list(pool.map(fetch,targets())))
