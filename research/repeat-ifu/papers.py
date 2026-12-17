from inventory import *
from concurrent.futures import ThreadPoolExecutor
terms={0:'159717',1:'MS1358',4:'J0224-4711',7:'RXCJ0600',8:'J0020-3653',10:'J0217-0208',12:'SGAS J1110',14:'CRISTAL-10'}
def find(job):
    i,key=job
    name='paper-'+str(i)
    query='fulltext "'+key+'" AND (fulltext "NIRSpec" OR fulltext "JWST")'
    req=requests.Request('GET','https://inspirehep.net/api/literature',params=dict(q=query,fields='titles,arxiv_eprints,dois',size=100)).prepare()
    row=dict(idx=i,term=key,url=req.url,status='',sha='',matches='',error='')
    hits=[]
    try:
        r=requests.get(req.url,timeout=80)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        (cache/name).write_bytes(r.content)
        r.raise_for_status()
        data=r.json()['hits']
        row['matches']=data['total']
        for d in data['hits']:
            rec=d['metadata']
            hits.append(dict(idx=i,key=key,title=rec['titles'][0]['title'],arxiv=rec.get('arxiv_eprints',[{}])[0].get('value',''),inspire=d['id']))
    except Exception as e:row['error']=str(e)[:140]
    print(key,row['matches'],row['error'],flush=True)
    return row,hits
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        data=list(pool.map(find,terms.items()))
    save('queries.csv',[r for r,_ in data])
    hits=[t for _,ts in data for t in ts]
    if hits:save('papers.csv',hits)
