"""Targeted searches for prior recognition of the foreground component."""
from priorlight import *
from prior import make
a,b=62.80317,-48.31677
def tasks():
    for key,q in [('coord','fulltext "041112.7" AND (fulltext "4819" OR fulltext "48:19")'),('eq','fulltext "62.803" AND fulltext "48.316"'),('alias','fulltext "0626m482-17572" OR fulltext "10995204493427876" OR fulltext "1461198709" OR fulltext "041112.76-481900"'),('redshift','(fulltext "J0411-4819" OR fulltext "J0411.2-4819") AND (fulltext "0.320" OR fulltext "0.321" OR fulltext "0.3205")'),('object','(fulltext "J0411-4819" OR fulltext "J0411.2-4819") AND (fulltext "superposition" OR fulltext "overlapping" OR fulltext "foreground galaxy" OR fulltext "MUSE")'),('positive','fulltext "J0411-4819"')]:
        yield key,make('https://inspirehep.net/api/literature',q=q,fields='titles,arxiv_eprints,dois',size=80)
    for key,host in [('viz-us','vizier.cfa.harvard.edu'),('viz-fr','vizier.cds.unistra.fr')]:
        yield key,make('https://'+host+'/viz-bin/asu-tsv',**{'-c':f'{a} {b}','-c.rs':2.0,'-out.max':100,'-out.add':'_r,_RAJ,_DEJ'})
    yield 'ned',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=.08,of='xml_main')
    where=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.0015))"
    yield 'gaia',tap('https://gea.esac.esa.int/tap-server/tap/sync',f'SELECT source_id,ra,dec FROM gaiadr3.gaia_source WHERE {where}')
    yield 'allwise',tap('https://irsa.ipac.caltech.edu/TAP/sync',f'SELECT designation,ra,dec FROM allwise_p3as_psd WHERE {where}')
    yield 'twomass',tap('https://irsa.ipac.caltech.edu/TAP/sync',f'SELECT designation,ra,dec FROM fp_psc WHERE {where}')
    yield 'catwise',tap('https://irsa.ipac.caltech.edu/TAP/sync',f'SELECT source_name,ra,dec FROM catwise_2020 WHERE {where}')
def retrieve(t):
    key,url=t
    meta=dict(key=key,url=url,status='',sha='',n='',error='')
    rows=[]
    try:
        r=requests.get(url,timeout=70)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if 'inspirehep' in url:
            hits=r.json()['hits']
            rows=[dict(key=key,id=x['id'],title=x['metadata']['titles'][0]['title'],arxiv=x['metadata'].get('arxiv_eprints',[{}])[0].get('value','')) for x in hits['hits']]
            assert hits['total']==len(rows)
        elif key.startswith('viz'):
            assert 'VizieR' in r.text[:180]
            for s in r.text.splitlines():
                if s.startswith('#Name: '):name=s[7:]
                try:dist,ra,dec=map(float,s.split('\t')[:3])
                except ValueError:continue
                rows.append(dict(key=key,id=name,ra=ra,dec=dec))
        elif key=='ned':
            from astropy.io.votable import parse
            tables=[d for d in parse(io.BytesIO(r.content)).iter_tables() if d.array is not None and len(d.array)]
            assert tables,'No interpretable rows'
            rows=[dict(key=key,id=t[1],ra=t[2],dec=t[3]) for t in tables[0].array]
        else:
            assert r.text.startswith(('source_id,','designation,','source_name,')),r.text[-140:]
            rows=[dict(key=key,id=next(iter(t.values())),ra=t['ra'],dec=t['dec']) for t in csv.DictReader(io.StringIO(r.text))]
        meta['n']=len(rows)
        if rows:save('prior-'+key+'.csv',rows)
    except Exception as e:meta['error']=str(e)[:143] or 'No usable response'
    print(key,meta['status'],meta['n'],meta['error'],flush=True)
    return meta
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('recognition.csv',list(pool.map(retrieve,tasks())))
