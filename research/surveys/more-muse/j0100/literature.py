from single import ra,dec
from prepare import *
gs.a,gs.b=float(ra),float(dec)
import xml.etree.ElementTree as ET
def jobs():
    yield 'arxiv',make('https://export.arxiv.org/api/query',search_query='all:"J0100+2802" OR all:"J0100" OR all:"J0100+28"',max_results=60)
    for i,q in enumerate(['(fulltext "J0100+2802" OR fulltext "J0100") AND fulltext "MUSE"','fulltext "116.28RR"', '(fulltext "J0100+2802" OR fulltext "J0100") AND (fulltext "5.10" OR fulltext "5.11")']):
        yield 'inspire'+str(i),make('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints',size=100)
    yield 'NED',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=f'{gs.a}d',lat=f'{gs.b}d',radius=.4,of='xml_main')
    yield 'SIM',make('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',REQUEST='doQuery',LANG='ADQL',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{gs.a},{gs.b},0.0065))",FORMAT='csv')
    yield 'openalex',make('https://api.openalex.org/works',search='("J0100+2802" OR "J0100") AND "MUSE"',per_page=50,select='title,doi,id')
def get(job):
    k,url=job
    rec=dict(service=k,url=url,status='',sha='',error='')
    refs=[]
    try:
        r=requests.get(url,timeout=70)
        rec.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        (dest/k).write_bytes(r.content)
        r.raise_for_status()
        if k=='arxiv':
            refs=[dict(service=k,title=t.findtext('{*}title'),ref=t.findtext('{*}id')) for t in ET.fromstring(r.content).findall('{*}entry')]
        if k.startswith('inspire'):
            refs=[dict(service=k,title=t['metadata']['titles'][0]['title'],ref='https://inspirehep.net/literature/'+str(t['id'])) for t in r.json()['hits']['hits']]
        if k=='openalex':
            refs=[dict(service=k,title=t['title'],ref=t['doi']) for t in r.json()['results']]
    except Exception as e:rec['error']=repr(e)[:120]
    print(k,rec['status'],len(refs),flush=True)
    return rec,refs
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:out=list(pool.map(get,jobs()))
    save('prior.csv',[r for r,_ in out])
    refs=[t for _,ts in out for t in ts]
    if refs:save('papers.csv',refs)
