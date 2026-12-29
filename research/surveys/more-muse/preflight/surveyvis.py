from verify_fields import *
from pathlib import Path
import io,csv
folder=cache.parent/'wide-coverage'
folder.mkdir(exist_ok=True)
def query(t):
    name=t['target']
    x,y=float(t['ra']),float(t['dec'])
    q=f"SELECT TOP 40 p.productid,p.provenance_name,a.uri,a.producttype FROM euclid.plane_euclid_dr1 p JOIN euclid.artifact_euclid_dr1 a ON p.planeid=a.planeid WHERE 1=CONTAINS(POINT('ICRS',{x},{y}),p.poly) AND p.provenance_name='DATA_RELEASE' AND p.productid='VIS'"
    url=make('https://irsa.ipac.caltech.edu/TAP/sync',REQUEST='doQuery',LANG='ADQL',QUERY=q,FORMAT='csv')
    row=dict(name=name,ra=x,dec=y,depth=t['min_seconds'],url=url,sha='',science='',error='')
    try:
        r=requests.get(url,timeout=110)
        r.raise_for_status()
        row['sha']=hashlib.sha256(r.content).hexdigest()
        assert r.text.startswith('productid,'),r.text[:135]
        (folder/(name+'.csv')).write_bytes(r.content)
        rows=list(csv.DictReader(io.StringIO(r.text)))
        row['science']=' '.join('https://irsacloud.ipac.caltech.edu/'+v['uri'] for v in rows if v['producttype']=='science')
    except Exception as e:row['error']=str(e)[:144]
    print(name,bool(row['science']),row['error'][:40],flush=True)
    return row
if __name__=='__main__':
    skip=('SPT','MACSJ','ACT-','MUSE-','GS347','LRD','J0100','J0148','DESJ','eRASS','LEDA 74840')
    jobs=[t for t in read('../rank.csv') if int(t['ids'])>=4 and not t['target'].startswith(skip) and float(t['min_seconds'])>2600 and '/' not in t['target']]
    with ThreadPoolExecutor(3) as p:save('coverage.csv',list(p.map(query,jobs)))
