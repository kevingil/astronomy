"""Resolve exposure identities and check field scales for additional targets."""
import sys,hashlib,json
from pathlib import Path
sys.path.insert(0,'..')
from survey import *
from inventory import make,requests
def run(label):
    t=next(r for r in read('../rank.csv') if r['target']==label)
    gs.a,gs.b=float(t['ra']),float(t['dec'])
    rows=sorted([r for r in read('../eso.csv') if r['target_name']==label and r['obs_id'].isdigit()],key=lambda r:r['t_min'])
    with ThreadPoolExecutor(2) as p:out=list(p.map(probe,rows))
    raw=[v for r in out for v in r['raw'].split()]
    print(label,len(set(raw)),len(raw),flush=True)
    save(label.replace(' ','')+'-blocks.csv',out)
def mast():
    req=dict(service='Mast.Caom.Cone',params=dict(ra=75.37271,dec=-7.55204,radius=.001),format='json',pagesize=1000,page=1)
    url=make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    r=requests.get(url,timeout=130)
    r.raise_for_status()
    table=r.json()
    assert table['status']=='COMPLETE'
    save('erass-cone.csv',[dict(url=url,sha=hashlib.sha256(r.content).hexdigest(),count=len(table['data']))])
    save('erass-mast.csv',[{k:t[k] for k in ['obsid','obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']} for t in table['data']])
if __name__=='__main__':
    with ThreadPoolExecutor(1) as p:
        job=p.submit(mast)
        for name in ['DESJ0603-3558','eRASS1J050129.5-073309']:run(name)
        job.result()
