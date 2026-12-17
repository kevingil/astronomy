from prep import *
def list_images():
    a,b=float(records[0]['center_ra']),float(records[0]['center_dec'])
    params=dict(columns='obsid,obs_id,obs_collection,instrument_name,proposal_id,filters,t_exptime,s_ra,s_dec,dataRights',
        filters=[dict(paramName=k,values=[v]) for k,v in [('proposal_id','6036'),('instrument_name','NIRCAM/IMAGE'),('dataRights','PUBLIC')]])
    req=dict(service='Mast.Caom.Filtered',params=params,format='json',pagesize=5000,page=1)
    res=requests.get('https://mast.stsci.edu/api/v0/invoke',params={'request':json.dumps(req)},timeout=110)
    res.raise_for_status()
    out=res.json()
    assert out['status']=='COMPLETE'
    store('mast-query.csv',[dict(url=res.url,n=len(out['data']),sha=hashlib.sha256(res.content).hexdigest())])
    rows=[{k:t[k] for k in ('obsid','obs_id','instrument_name','proposal_id','filters','t_exptime','s_ra','s_dec')} for t in out['data'] if t['instrument_name']=='NIRCAM/IMAGE' and t['dataRights']=='PUBLIC']
    store('mast.csv',rows)
if __name__=='__main__':list_images()
