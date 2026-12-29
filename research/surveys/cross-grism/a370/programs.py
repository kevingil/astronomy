"""Look for catalog releases by program title, PI and alias, including repository data."""
from prep import *
from concurrent.futures import ThreadPoolExecutor
def jobs():
    for i,s in enumerate(['title MAGNIF and (title JWST or title galaxies or title grism)', 'fulltext "3538" and fulltext "Abell 370" and fulltext "grism" and date > 2024-01-01', 'fulltext "A370" and fulltext "F300M" and fulltext "grism" and date > 2024-01-01']):
        yield 'ins'+str(i),'https://inspirehep.net/api/literature',dict(q=s,fields='titles,arxiv_eprints,dois',size=100)
    for i,s in enumerate(['"MAGNIF" AND ("NIRCam" OR "grism")','"Abell 370" AND ("grism" OR "WFSS")']):
        yield 'data'+str(i),'https://api.datacite.org/dois',dict(query=s,**{'page[size]':100})
        yield 'zen'+str(i),'https://zenodo.org/api/records',dict(q=s,size=30)
    yield 'stsci3538','https://www.stsci.edu/jwst-program-info/download/jwst/pdf/3538/',{}
def lookup(job):
    name,url,par=job
    row=dict(key=name,url=requests.Request('GET',url,params=par).prepare().url,status='',sha='',total='',error='')
    papers=[]
    try:
        r=requests.get(url,params=par,timeout=60)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        (folder/name).write_bytes(r.content)
        r.raise_for_status()
        if name.startswith('stsci'):
            import subprocess
            subprocess.run(['pdftotext','-layout','-',str(folder/(name+'.txt'))],input=r.content,check=True)
            return row,papers
        obj=r.json()
        def add(title,key):papers.append(dict(name=name,title=' '.join(str(title).split()),ref=key))
        if name.startswith('data'):
            row['total']=obj['meta']['total']
            for e in obj['data']:add(e['attributes']['titles'][0]['title'],e['id'])
        else:
            row['total']=obj['hits']['total']
            for e in obj['hits']['hits']:
                m=e['metadata']
                if name.startswith('ins'):add(m['titles'][0]['title'],m.get('arxiv_eprints',[{}])[0].get('value',e['id']))
                else:add(m['title'],m.get('doi',e['id']))
    except Exception as e:row['error']=str(e)[:125]
    print(name,row['status'],row['total'],len(papers),flush=True)
    return row,papers
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:res=list(p.map(lookup,jobs()))
    store('program-queries.csv',[t for t,_ in res])
    store('program-records.csv',[r for _,ls in res for r in ls])
