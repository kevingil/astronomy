from survey import *
import re
def jobs():
    for name,expr in [('gmos','fulltext "GS-2017B-Q-48"'),('field','fulltext "0411-4819" AND (fulltext "Gemini" OR fulltext "GMOS")'),('coord','fulltext "04:11:12.76" OR fulltext "041112.76" OR fulltext "62.803176"'),('legacy','fulltext "041112.80-481900" OR fulltext "0626m482-10246" OR fulltext "171821_236"')]:
        yield name,make('https://inspirehep.net/api/literature',q=expr,fields='titles,arxiv_eprints',size=100)
    yield 'openalex',make('https://api.openalex.org/works',search='"SPT-CL J0411-4819"',select='id,title,doi',per_page=70)
    yield 'arxiv',make('https://export.arxiv.org/api/query',search_query='all:"J0411-4819"',max_results=60)
    yield 'lens','https://arxiv.org/pdf/2603.18376'
    yield 'telbib',make('https://telbib.eso.org/',programid='116.28YT')
def search(t):
    key,url=t
    m=dict(key=key,url=url,status='',sha='',n='',error='')
    try:
        r=requests.get(url,timeout=50)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if key=='lens':
            a=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,capture_output=True,check=True).stdout.decode(errors='replace')
            rows=[dict(page=i+1,text=' '.join(s.split())[:178]) for i,p in enumerate(a.split('\f')) for s in p.splitlines() if re.search('0411|2017B-Q-48|VIMOS|62.8031',s)]
        elif key=='telbib':
            rows=[dict(text=' '.join(s.split())[:175]) for s in r.text.splitlines() if re.search('116.28YT|No records|No results|No matches',s,re.I)]
        elif key=='openalex':rows=r.json()['results']
        elif key=='arxiv':
            import xml.etree.ElementTree as ET
            rows=[dict(id=t.find('{*}id').text,title=t.find('{*}title').text) for t in ET.fromstring(r.content).findall('{*}entry')]
        else:
            hits=r.json()['hits']
            rows=[dict(id=h['id'],title=h['metadata']['titles'][0]['title'],arxiv=h['metadata'].get('arxiv_eprints',[{}])[0].get('value','')) for h in hits['hits']]
            assert len(rows)==hits['total']
        if rows:save('study-'+key+'.csv',rows)
        m['n']=len(rows)
    except Exception as e:m['error']=str(e)[:150] or 'check response'
    print(key,m['status'],m['n'],m['error'][:40],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:save('study.csv',list(pool.map(search,jobs())))
