"""Look for catalog releases by program title, PI and alias, including repository data."""
from prep import *
from concurrent.futures import ThreadPoolExecutor
def jobs():
    for i,s in enumerate(['(a Schouws or a Hodge) and date > 2025-01-01 and (fulltext "6480" or fulltext "6036" or fulltext "F410M")',
                         '(fulltext "REBELS-25" or fulltext "REBELS25" or fulltext "UVISTA-Y-3") and date > 2025-01-01 and (fulltext "NIRCam" or fulltext "WFSS")',
                         'fulltext "Schouws" and fulltext "grism" and fulltext "7.074"','fulltext "Y-003" and fulltext "F410M"']):
        yield 'ins'+str(i),'https://inspirehep.net/api/literature',dict(q=s,fields='titles,arxiv_eprints,dois',size=100)
    for i,s in enumerate(['creators.name:Schouws AND (JWST OR NIRCam OR REBELS)','"JWST" AND ("JWST 6036" OR "JWST 6480" OR "UVISTA-Y-003" OR "REBELS25" OR "REBELS-25") AND (catalog OR emitters OR WFSS OR grism OR NIRCam)','"Revealing the Lifecycle and Environment of Massive" OR "JWST+ALMA reveals the earliest-known"']):
        yield 'data'+str(i),'https://api.datacite.org/dois',dict(query=s,**{'page[size]':100})
    for i,s in enumerate(['creators.name:Schouws AND (JWST OR REBELS)','(REBELS-25 OR "UVISTA-Y-003") AND (NIRCam OR grism OR WFSS)']):
        yield 'zen'+str(i),'https://zenodo.org/api/records',dict(q=s,size=25)
    for i,name in enumerate(['Sander Schouws','Jacqueline Hodge']):
        yield 'cross'+str(i),'https://api.crossref.org/works',{'query.author':name,'query.bibliographic':'JWST NIRCam emission galaxies 7','filter':'from-pub-date:2025-01-01','rows':30,'select':'title,DOI,author'}
    for k in ['6036','6480']:
        yield 'stsci'+k,f'https://www.stsci.edu/jwst-program-info/download/jwst/pdf/{k}/',{}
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
        elif name.startswith('cross'):
            row['total']=obj['message']['total-results']
            for e in obj['message']['items']:
                if any(a.get('family','').lower() in ['hodge','schouws'] for a in e.get('author',[])):add(e.get('title',[''])[0],e['DOI'])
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
