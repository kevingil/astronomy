from match import *
def search(q):
    a,b=q['ra'],q['dec']
    params=dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.0009))")
    url='https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'
    rec=dict(trial=q['id'],url=requests.Request('GET',url,params=params).prepare().url,sha='',status='',n='',error='')
    hits=[]
    try:
        r=requests.get(url,params=params,timeout=65)
        rec.update(sha=hashlib.sha256(r.content).hexdigest(),status=r.status_code)
        r.raise_for_status()
        src=list(csv.DictReader(io.StringIO(r.text)))
        rec['n']=len(src)
        if src:
            d=coords(src).separation(coords([q])).arcsec
            hits=[dict(trial=q['id'],sep=v,**t) for v,t in sorted(zip(d,src),key=lambda p:p[0])]
    except Exception as e:rec['error']=str(e)[:110]
    return rec,hits
if __name__=='__main__':
    trials=table('results.csv' if Path('results.csv').exists() else 'trials.csv')
    rows=[r for r in trials if r['sign']=='1' and (r.get('repeat')=='1' or min(float(t['sep']) for t in table('matches.csv') if t['trial']==r['id'])>.15)]
    with ThreadPoolExecutor(2) as p:res=list(p.map(search,rows))
    store('known-queries.csv',[t for t,_ in res])
    hits=[v for _,lst in res for v in lst]
    if hits:store('known.csv',hits)
