from lookup import *
def tasks():
    for name,query in [('aspire','titles.title:ASPIRE AND (JWST OR quasar OR OIII)'),('j0224','"J0224-4711" OR "J0224−4711"'),('ganifs','"GA-NIFS" AND "quasar"')]:
        yield 'datacite-'+name,make('https://api.datacite.org/dois',query=query,**{'page[size]':100})
    for name,query in [('aspire','title:ASPIRE AND (JWST OR quasar OR OIII)'),('j0224','"J0224-4711"')]:
        yield 'zenodo-'+name,make('https://zenodo.org/api/records',q=query,size=25)
    for k,q in enumerate(['title ASPIRE and (title galaxies or title catalog or title quasar or title emitters)','fulltext "J0224" and fulltext "6.521"','fulltext "J0224" and fulltext "Prieto" and fulltext "JWST"']):
        yield 'inspire-'+str(k),make('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints,dois',size=100)
def get(job):
    key,url=job
    row=dict(key=key,url=url,status='',sha='',error='')
    papers=[]
    try:
        res=requests.get(url,timeout=60)
        row.update(status=res.status_code,sha=hashlib.sha256(res.content).hexdigest())
        (dest/key).write_bytes(res.content)
        res.raise_for_status()
        data=res.json()
        if key.startswith('datacite'):
            for a in data['data']:
                papers.append(dict(key=key,title=a['attributes']['titles'][0]['title'],id=a['id']))
        else:
            for a in data['hits']['hits']:
                m=a['metadata']
                papers.append(dict(key=key,title=m['titles'][0]['title'] if 'titles' in m else m['title'],id=m.get('arxiv_eprints',[{}])[0].get('value',a['id'])))
    except Exception as err:row['error']=str(err)[:150]
    print(key,row['status'],len(papers),flush=True)
    return row,papers
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:out=list(p.map(get,tasks()))
    save('queries.csv',[r for r,_ in out])
    save('matches.csv',[t for _,lst in out for t in lst])
