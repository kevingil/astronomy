from prior import *
import subprocess
def cone():
    q=table('trials.csv')[3]
    params=dict(ra=float(q['ra']),dec=float(q['dec']),radius=.0005)
    req=dict(service='Mast.Caom.Cone',params=params,format='json',pagesize=5000,page=1)
    r=requests.get('https://mast.stsci.edu/api/v0/invoke',params={'request':json.dumps(req)},timeout=150)
    r.raise_for_status()
    data=r.json()
    assert data['status']=='COMPLETE'
    store('pair-query.csv',[dict(url=r.url,n=len(data['data']),sha=hashlib.sha256(r.content).hexdigest())])
    rows=[{k:t[k] for k in ['obsid','obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights']} for t in data['data'] if t['obs_collection'] in ('JWST','HST')]
    if rows:store('pair.csv',rows)
def pdf(ref):
    r=requests.get('https://arxiv.org/pdf/'+ref,timeout=95)
    r.raise_for_status()
    subprocess.run(['pdftotext','-layout','-',str(folder/(ref+'.txt'))],input=r.content,check=True)
    store('paper-'+ref+'.csv',[dict(url=r.url,sha=hashlib.sha256(r.content).hexdigest())])
def find():
    jobs=[]
    for i,s in enumerate(['fulltext "UVISTA-Y-003" and fulltext "JWST"','fulltext "6480" and fulltext "F410M" and fulltext "COSMOS"','fulltext "6036" and fulltext "F410M" and fulltext "grism"','fulltext "7.075" and fulltext "COSMOS" and fulltext "JWST"']):
        jobs.append(('inspire-extra'+str(i),'https://inspirehep.net/api/literature',dict(q=s,fields='titles,arxiv_eprints,dois',size=90)))
    out=list(map(get,jobs))
    store('extra.csv',[r for r,_ in out])
    lst=[r for _,rs in out for r in rs]
    if lst:store('extra-papers.csv',lst)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:
        jobs=[p.submit(cone),p.submit(pdf,'2608.25982'),p.submit(find)]
        for q in jobs:q.result()
