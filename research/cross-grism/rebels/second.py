import catalogs
import direct
from direct import *
if __name__=='__main__':
    jobs=sorted([t for t in table('pair.csv') if t['dataRights']=='PUBLIC' and t['proposal_id']=='6480' and t['instrument_name']=='NIRCAM/IMAGE'],key=lambda t:t['filters'])
    direct.q=table('trials.csv')[3]
    with ThreadPoolExecutor(2) as p:
        res=list(p.map(catalogs.fetch,jobs))
        store('second-cameras.csv',[r for r,_ in res])
        store('second-cat.csv',[q for _,lst in res for q in lst])
        data=list(p.map(stamp,jobs))
        store('second-stamp.csv',[r for r,_ in data])
