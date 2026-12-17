from positions import *
from prior import make
import json
terms={'host':'fulltext "041115.33-481837" OR fulltext "041115.74-481902" OR fulltext "041115.3-481837" OR fulltext "0626m482-18453" OR fulltext "0626m482-18580"',
'tails':'(fulltext "0411-4819" OR fulltext "0411-48") AND (fulltext "jellyfish" OR fulltext "ram pressure" OR fulltext "ionized tail" OR fulltext "gas tails" OR fulltext "stripped gas")',
'coordinates':'(fulltext "62.81383" OR fulltext "62.81547" OR fulltext "62.81382" OR fulltext "62.81548") AND fulltext "48.31"',
'program':'fulltext "116.28YT" OR fulltext "116.28YT.001"',
'nearby':'fulltext "0411-4819" AND (fulltext "0.431" OR fulltext "0.262" OR fulltext "0.409")'}
def query(task):
    label,term=task
    url=make('https://inspirehep.net/api/literature',q=term,fields='titles,arxiv_eprints,dois',size=150)
    rows=[]
    r=requests.get(url,timeout=60)
    total=-1
    if r.ok:
        data=r.json()['hits']
        total=data['total']
        for t in data['hits']:
            m=t['metadata']
            rows.append(dict(key=label,id=t['id'],arxiv=m.get('arxiv_eprints',[{}])[0].get('value',''),title=m['titles'][0]['title']))
    print(label,total,flush=True)
    return dict(key=label,url=url,sha=hashlib.sha256(r.content).hexdigest(),total=total,status=r.status_code),rows
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(query,terms.items()))
    save('queries.csv',[t for t,_ in out])
    rows=[q for _,items in out for q in items]
    if rows:save('papers.csv',rows)
    else:Path('papers.csv').write_text('key,id,arxiv,title\n')
    d=json.loads((cache/'prior-skydex').read_text())
    print(d['truncated'])
    paths=[dict(path=r['path']) for r in d['tree'] if any(z in r['path'].lower() for z in ['0411-48','041115','0626m482','jellyfish'])]
    if paths:save('prior-paths.csv',paths)
