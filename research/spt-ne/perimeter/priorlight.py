from examine import *
from prior import tap
import requests,csv,io
def jobs():
    for i,a,b in areas():
        pos=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.002))"
        for key in ['q1','wide_survey','deep_survey']:
            tab='euclid_dr1_mer_catalogue_'+key if key!='q1' else 'euclid_q1_mer_catalogue'
            yield i,key,tap('https://irsa.ipac.caltech.edu/TAP/sync',f'SELECT TOP 100 * FROM {tab} WHERE {pos}')
        yield i,'SIMBAD',tap('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f'SELECT main_id,ra,dec,otype,rvz_redshift FROM basic WHERE {pos}')
def fetch(task):
    i,key,url=task
    t=dict(area=i,key=key,url=url,status='',sha='',n='',error='')
    out=[]
    try:
        r=requests.get(url,timeout=50)
        t.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        assert r.text.startswith(('object_id,','main_id,'))
        a=list(csv.DictReader(io.StringIO(r.text)))
        for q in a:
            out.append(dict(area=i,key=key,id=q.get('object_id',q.get('main_id')),ra=q['ra'],dec=q['dec'],parent=q.get('parent_id',''),deblended=q.get('deblended_flag',''),z=q.get('rvz_redshift','')))
        t['n']=len(out)
    except Exception as e:t['error']=str(e)[:118] or 'unexpected format'
    print(i,key,t['status'],t['n'],t['error'],flush=True)
    return t,out
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:q=list(pool.map(fetch,jobs()))
    save('catalogs.csv',[t for t,_ in q])
    save('sky.csv',[r for _,s in q for r in s])
