import sys,json,hashlib
sys.path.insert(0,'..')
from survey import *
from inventory import make,requests
def query(args):
    key,expr=args
    url=make('https://inspirehep.net/api/literature',q=expr,fields='titles,arxiv_eprints,abstracts,dois',size=60)
    r=requests.get(url,timeout=65)
    r.raise_for_status()
    data=r.json()['hits']
    out=[]
    for row in data['hits']:
        t=row['metadata']
        out.append(dict(search=key,id=row['id'],arxiv=t.get('arxiv_eprints',[{}])[0].get('value',''),title=t['titles'][0]['title']))
        if key=='erass':print(out[-1]['title'],t.get('abstracts',[{}])[0].get('value','')[:190],flush=True)
    return dict(search=key,url=url,sha=hashlib.sha256(r.content).hexdigest(),total=data['total']),out
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:
        res=list(p.map(query,[('erass','fulltext "J050129.5-073309" OR fulltext "050129.5" OR fulltext "114.27CU"'),('des','fulltext "J0603-3558" OR fulltext "0603-3558"')]))
    save('queries.csv',[t for t,_ in res])
    rows=[t for _,data in res for t in data]
    if rows:save('papers.csv',rows)
