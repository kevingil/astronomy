"""Check the published SPT-GMOS sample by authors, designations and region."""
import sys,requests,io,hashlib,csv,math,json,subprocess
sys.path.insert(0,'../..')
from prior import make,tap
from retrieve import save,read,ThreadPoolExecutor,cache
ra,dec=62.803175838516054,-48.316786274425
def offset(u,v):
    return (ra-float(u))*math.cos(math.radians(dec))*3600,(float(v)-dec)*3600
def sep(u,v):return math.hypot(*offset(u,v))
def tasks():
    sim='https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'
    where="1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',62.8164,-48.3181,0.115))"
    yield 'designations',tap(sim,f"SELECT TOP 500 main_id,id,ra,dec,rvz_redshift,rvz_bibcode FROM basic JOIN ident ON basic.oid=ident.oidref WHERE {where} AND id LIKE '[BRS2016]%'")
    yield 'biblio',tap(sim,f"SELECT TOP 500 main_id,ra,dec,rvz_redshift,rvz_bibcode FROM basic WHERE {where} AND rvz_bibcode='2016ApJS..227....3B'")
    yield 'neighbors',tap(sim,f"SELECT TOP 500 main_id,ra,dec,rvz_redshift,rvz_bibcode FROM basic WHERE {where} AND rvz_redshift BETWEEN 0.317 AND 0.324")
    yield 'refs',tap(sim,f"SELECT TOP 500 main_id,ra,dec,rvz_redshift,rvz_bibcode FROM basic JOIN has_ref ON basic.oid=has_ref.oidref JOIN ref ON ref.oidbib=has_ref.oidbibref WHERE {where} AND bibcode='2016ApJS..227....3B'")
    yield 'ned',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon='62.8164d',lat='-48.3181d',radius=6.9,of='xml_main')
    yield 'doi','https://inspirehep.net/api/arxiv/1609.05211'
    yield 'paper','https://arxiv.org/pdf/1609.05211'
    yield 'cds','https://vizier.cds.unistra.fr/viz-bin/VizieR?-source=J/ApJS/227/3'
def fetch(t):
    k,url=t
    m=dict(source=k,url=url,status='',sha='',bytes='',count='',error='')
    try:
        r=requests.get(url,timeout=50)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest(),bytes=len(r.content))
        r.raise_for_status()
        if k=='paper':
            assert m['sha']==next(t['sha'] for t in read('../articles.csv') if t['arxiv']=='1609.05211')
            text=subprocess.run(['pdftotext','-layout','-','-'],input=r.content,capture_output=True,check=True).stdout
            (cache/'242-bayliss.txt').write_bytes(text)
        elif k=='doi':
            data=r.json()['metadata']
            print(data.get('dois'),data.get('publication_info'),flush=True)
        elif k=='cds':
            print(r.text[:250],flush=True)
        else:
            if k=='ned':
                from astropy.io.votable import parse
                tables=[d for d in parse(io.BytesIO(r.content)).iter_tables() if d.array is not None and len(d.array)]
                rows=[dict(main_id=t[1],ra=t[2],dec=t[3],rvz_redshift=t[6]) for t in tables[0].array if 'BRS2016' in str(t[1])]
            else:
                assert r.text.startswith(('main_id,','"main_id"')),r.text[-200:]
                rows=list(csv.DictReader(io.StringIO(r.text)))
            for row in rows:row['sep']=sep(row['ra'],row['dec'])
            m['count']=len(rows)
            if rows:save(k+'.csv',sorted(rows,key=lambda t:t['sep']))
    except Exception as e:m['error']=str(e)[:205] or 'unexpected response'
    print(k,m['status'],m['count'],m['error'],flush=True)
    return m
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('survey.csv',list(pool.map(fetch,tasks())))
