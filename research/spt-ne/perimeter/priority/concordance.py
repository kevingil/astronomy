from survey import *
from pathlib import Path
def audit():
    matches=[]
    evidence=[]
    for key in ['BRS2','DBL2','Jac2']:
        path=Path(f'../../../ab/catalog/SW-{key}.tsv')
        meta=next(t for t in read('../../../ab/catalog/requests.csv') if t['field']=='SW' and t['service']==key)
        table_sha=hashlib.sha256(path.read_bytes()).hexdigest()
        text=path.read_text()
        assert '-c=62.79567+-48.3276&-c.rs=60&-out.max=99' in text and 'QUERY_STATUS=ERROR' not in text
        assert sep(62.79567,-48.3276)<45
        for line in text.splitlines():
            if line.startswith('#Name: '):table=line[7:]
            if line.startswith('#') or not line.strip():continue
            p=line.split('\t')
            try:distance,u,v=map(float,p[:3])
            except ValueError:continue
            matches.append(dict(key=key,table=table,ra=u,dec=v,sep=sep(u,v),center_distance=distance,source=' '.join(p[3:5]),z=p[7].strip() if table=='J/ApJS/227/3/table3' else ''))
        m=[t for t in matches if t['key']==key]
        assert 0<len(m)<99
        evidence.append(dict(key=key,url=meta['url'],raw_sha=meta['sha'],normalized_sha=table_sha,radius=60,offset=sep(62.79567,-48.3276),rows=len(m),nearest=min(t['sep'] for t in m)))
    save('vizier.csv',evidence)
    save('published.csv',sorted(matches,key=lambda q:q['sep']))
    sim=read('biblio.csv')
    assert len(sim)==54 and set(t['main_id'] for t in sim)==set(t['main_id'] for t in read('designations.csv') if t['rvz_bibcode']=='2016ApJS..227....3B')
    ned=read('ned.csv')
    for t in sim:
        ra0,dec0=map(float,[t['ra'],t['dec']])
        dist=lambda r:math.hypot((ra0-float(r['ra']))*2394,(dec0-float(r['dec']))*3600)
        vz=min([r for r in matches if r['z']],key=dist)
        nd=min(ned,key=dist)
        t['vizier_sep']=dist(vz) if dist(vz)<.25 else ''
        if t['vizier_sep']!='':assert abs(float(vz['z'])-float(t['rvz_redshift']))<.00001
        t['ned_sep']=dist(nd) if dist(nd)<.25 else ''
        t['in_cone']=int(math.hypot((ra0-62.79567)*2394,(dec0+48.3276)*3600)<60)
    print(len(sim),sum(t['in_cone'] for t in sim),sum(t['vizier_sep']!='' for t in sim),sum(t['ned_sep']!='' for t in sim))
    print('Nearest sky',sim[0])
    print('Nearest redshift',min(sim,key=lambda r:abs(float(r['rvz_redshift'])-.32047)))
    save('coverage.csv',sim)
if __name__=='__main__':audit()
