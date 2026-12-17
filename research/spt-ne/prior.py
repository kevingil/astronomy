"""Record queries, failures and response hashes. Keep raw responses in cache."""
from retrieve import cache,base,read,save,requests,hashlib,ThreadPoolExecutor
from datetime import datetime,timezone
import urllib.parse

a,b=62.80416,-48.31712
def make(url,**params):
    return requests.Request('GET',url,params=params).prepare().url
def tap(url,sql):
    return make(url,REQUEST='doQuery',LANG='ADQL',QUERY=sql,FORMAT='csv',MAXREC=10000)

def queries():
    for t in read(base/'../ab/catalog/requests.csv'):
        if t['field']=='NE' and t['service'] in ('MER','NED','SIM','LS','DES','DESI','NSC','SDSS','EDQ1','MOD'):
            yield t['service'],t['url']
    for key,cat in [('gaia','I/355/gaiadr3'),('cluster','J/ApJS/227/3'),('cluster2','J/ApJS/232/15'),('vista','II/367/vhs_dr5'),('all','')]:
        p={'-c':f'{a} {b}','-c.rs':5,'-out.max':200,'-out.add':'_r,_RAJ,_DEJ','-sort':'_r'}
        if cat: p['-source']=cat
        yield key,make('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**p)
    for key,query in [('coords','fulltext "041113.0" AND fulltext "4819"'),('z','fulltext "0411-4819" AND (fulltext "0.412" OR fulltext "0.413")'),('prog','fulltext "116.28YT"'),('aliases','fulltext "0626m482-17641" OR fulltext "10995204493427945" OR fulltext "041113.00-481901"')]:
        yield key,make('https://inspirehep.net/api/literature',q=query,fields='titles,arxiv_eprints',size=80)
    yield 'eso',make('https://telbib.eso.org/',programid='116.28YT')
    yield 'skydex','https://api.github.com/repos/macrogrants/skydex/git/trees/main?recursive=1'
    yield 'mast',make('https://mast.stsci.edu/api/v0.1/caom/cone.json',ra=a,dec=b,radius=.0015)

def fetch(job):
    name,url=job
    out=cache/('prior-'+name)
    row=dict(service=name,url=url,utc=datetime.now(timezone.utc).isoformat(),status='',sha='',bytes='',error='')
    try:
        r=requests.get(url,timeout=65)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
        out.write_bytes(r.content)
        r.raise_for_status()
    except Exception as e:
        row['error']=str(e)[:125]
    print(name,row['bytes'],row['status'],row['error'],flush=True)
    return row
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        save(base/'prior.csv',list(pool.map(fetch,queries())))
