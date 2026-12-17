from literature import *
import csv,io
def catalog(job):
    key,url=job
    rows=[]
    meta=dict(key=key,url=url,status='',sha='',n='',error='')
    try:
        r=requests.get(url,timeout=145)
        meta.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        if key.startswith('viz'):
            assert 'VizieR' in r.text[:120]
            for line in r.text.splitlines():
                if line.startswith('#Name: '):name=line[7:]
                if line.startswith('#Title: '):title=line[8:]
                if not line or line.startswith('#'):continue
                try:sep,ra,dec=map(float,line.split('\t')[:3])
                except ValueError:continue
                rows.append(dict(key=key,table=name,label=title,ra=ra,dec=dec,entry=' '.join(line.split('\t')[3:])[:115]))
        if key.startswith('sim'):
            for t in csv.DictReader(r.text.splitlines()):
                rows.append(dict(key=key,table='SIMBAD',label=t['main_id'],ra=t['ra'],dec=t['dec'],entry=t['otype']+' '+t['rvz_redshift']))
        if key.startswith('ned'):
            from astropy.io.votable import parse
            t=next(d for d in parse(io.BytesIO(r.content)).iter_tables() if d.array is not None and len(d.array))
            for v in t.array:rows.append(dict(key=key,table='NED',label=v[1],ra=v[2],dec=v[3],entry=str(v[4])+' '+str(v[6])))
        meta.update(n=len(rows))
    except Exception as e:meta.update(error=str(e)[:128])
    print(key,meta['status'],meta['n'],meta['error'],flush=True)
    return meta,rows
def jobs():
    a,b=62.81460,-48.31251
    yield 'sim',make('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.004))")
    yield 'ned',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=.23,of='xml_main')
    yield 'viz-host',make('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**{'-c':'62.8138315 -48.3104909','-c.rs':2.5,'-out.add':'_r,_RAJ,_DEJ','-out.max':30})
    yield 'viz-tip',make('https://vizier.cfa.harvard.edu/viz-bin/asu-tsv',**{'-c':'62.81524 -48.31398','-c.rs':3,'-out.add':'_r,_RAJ,_DEJ','-out.max':30})
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        out=list(pool.map(catalog,jobs()))
        q=list(pool.map(query,[('aliases','(fulltext "J0411-4819" OR fulltext "041113.88" OR fulltext "J0411.2-4819" OR fulltext "EUCL-Q1-CL-0") AND (fulltext "stripping" OR fulltext "jellyfish" OR fulltext "MUSE" OR fulltext "plume")'),('cluster','fulltext "J0411-4819" AND fulltext "0.431"'),('positive','fulltext "J0411-4819"')]))
    save('counterpart-queries.csv',[r for r,_ in out])
    items=[t for _,g in out for t in g]
    if items:save('counterparts.csv',items)
    save('alias-queries.csv',[r for r,_ in q])
    if any(g for _,g in q): save('aliases.csv',[t for _,g in q for t in g])
