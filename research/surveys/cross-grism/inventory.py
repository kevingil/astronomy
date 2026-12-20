"""Public NIRCam grism observations in the MAST observation service."""
import json,sys,requests,hashlib,csv
from pathlib import Path
from datetime import datetime,timezone
root=Path(__file__).resolve().parent
cache=root.parents[1]/'xrayhunt_runs'/'cross-grism'
cache.mkdir(exist_ok=True,parents=True)

def save(f,rows):
    with (root/f).open('w') as h:
        writer=csv.DictWriter(h,rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def read(f):
    with (root/f).open() as h:
        return list(csv.DictReader(h))

def fetch():
    params=dict(columns='obsid,obs_id,obs_collection,instrument_name,dataproduct_type,proposal_id,target_name,s_ra,s_dec,t_min,t_max,t_exptime,filters,dataRights',
                filters=[dict(paramName=k,values=[v]) for k,v in [('obs_collection','JWST'),('instrument_name','NIRCAM/GRISM'),('dataRights','PUBLIC'),('intentType','science')]])
    query=dict(service='Mast.Caom.Filtered',params=params,format='json',pagesize=25000,page=1)
    r=requests.get('https://mast.stsci.edu/api/v0/invoke',params={'request':json.dumps(query)},timeout=120)
    print(r.status_code,len(r.content),r.text[:135],flush=True)
    r.raise_for_status()
    resp=r.json()
    print(resp.get('paging'),resp.get('status'),len(resp.get('data',[])))
    assert resp['status']=='COMPLETE' and resp['data']
    (cache/'inventory.json').write_bytes(r.content)
    save('requests.csv',[dict(url=r.url,utc=datetime.now(timezone.utc).isoformat(),sha=hashlib.sha256(r.content).hexdigest(),n=len(resp['data']))])
    save('observations.csv',resp['data'])
if __name__=='__main__':fetch()
