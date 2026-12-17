"""Survey tables from public TAP services for the foreground component."""
from products import *
import io,csv
noir='https://datalab.noirlab.edu/tap/sync'
sm='https://api.skymapper.nci.org.au/public/tap/sync'
eso='https://archive.eso.org/tap_cat/sync'
def query(t):
    key,host,q=t
    url=requests.Request('GET',host,params=dict(REQUEST='doQuery',LANG='ADQL',QUERY=q,FORMAT='csv',MAXREC=10000)).prepare().url
    m=dict(key=key,url=url,status='',sha='',n='',error='')
    rows=[]
    try:
        r=requests.get(url,timeout=49)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        assert '<' not in r.text[:25],r.text[-240:]
        rows=list(csv.DictReader(io.StringIO(r.text)))
        m.update(n=len(rows))
    except Exception as e:m['error']=str(e)[:255]
    print(key,m['n'],m['error'],flush=True)
    return m,rows
def inventory():
    jobs=[(k,h,'SELECT table_name FROM TAP_SCHEMA.tables') for k,h in [('sm',sm),('noir',noir),('eso',eso)]]
    with ThreadPoolExecutor(3) as pool:
        meta=[]
        for m,rows in pool.map(query,jobs):
            meta.append(m)
            names=[list(t.values())[0] for t in rows]
            keep=[n for n in names if any(s in n.lower() for s in ('des_','delve','vhs','vista','catwise','dr4.','nsc_dr3','spt_','specz','redshift','euclid','unions','galex','erosita','wise.')) and 'xmatch' not in n.lower()]
            print(keep[:150])
            if keep:save(m['key']+'-tables.csv',[dict(name=n) for n in keep])
        save('tables.csv',meta)
if __name__=='__main__':inventory()
