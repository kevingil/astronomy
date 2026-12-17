import io,hashlib,requests,csv,urllib.parse,warnings
from astropy.cosmology import Planck18
from astropy.io.votable import parse
from astropy.coordinates import SkyCoord
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
def save(p,rows):
    with open(p,'w') as f:
        w=csv.DictWriter(f,rows[0],lineterminator='\n');w.writeheader();w.writerows(rows)
targets={
'ACT 200':(63.547706,-46.207190,.71085,'gas'),
'ACT 192':(63.5537346,-46.2073575,1.14654,'conditional'),
'ACT 4':(63.549936,-46.208847,.71085,'conditional'),
'SPT A':(62.796127,-48.327938,.921886,'gas'),
'SPT B':(62.794372,-48.326549,.921936,'gas'),
'SPT 226':(62.814358,-48.317349,.40974,'gas'),
'SPT 379':(62.8170103,-48.3168455,.40994,'conditional'),
'SPT 318':(62.82184252,-48.31197868,None,'unknown'),
'SPT 186':(62.81711692,-48.31114021,None,'unknown'),
'SPT 242':(62.803176,-48.316786,.32047,'prior image'),
'SPT 84':(62.804145,-48.317131,.41259,'prior image'),
'SPT 89':(62.814962,-48.313324,None,'prior image'),
'SPT 95':(62.819737,-48.315922,2.6627,'known arc region'),
'J0454 SW':(73.507235,-44.809093,6.33306,'gas candidate'),
'E0489':(150.087085,2.305920,None,'unknown'),
'E0525 B':(150.135339,2.284396,None,'unknown'),
'COSMOS 676074 outskirts':(150.127744,2.292665,.27893,'gas'),
'REBELS north':(150.136494,1.731686,7.0744,'conditional')}
def distances():
    return [dict(name=k,ra=a,dec=b,status=status,z=z or '',DL_Gpc=round(Planck18.luminosity_distance(z).value/1000,4) if z else '',lookback_Gyr=round(Planck18.lookback_time(z).value,4) if z else '') for k,(a,b,z,status) in targets.items()]
def jobs():
    for k,(a,b,angle) in {'SPT':(62.808,-48.318,53),'ACT':(63.55,-46.208,24),'J0454':(73.507235,-44.809093,12),'E0489':(150.087085,2.30592,10),'E0525':(150.1315,2.289,35),'REBELS':(150.136494,1.731686,12)}.items():
        yield k,a,b,angle,'SIMBAD','https://simbad.cfa.harvard.edu/simbad/sim-tap/sync?'+urllib.parse.urlencode(dict(request='doQuery',lang='adql',format='csv',query=f"SELECT TOP 500 main_id,ra,dec,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},{angle/3600}))"))
        yield k,a,b,angle,'NED','https://ned.ipac.caltech.edu/cgi-bin/objsearch?'+urllib.parse.urlencode(dict(search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=angle/60,of='xml_main'))
def pull(job):
    k,a,b,angle,cat,u=job
    m=dict(field=k,cat=cat,url=u,sha='',n='',error='')
    out=[]
    try:
        r=requests.get(u,timeout=55)
        r.raise_for_status();m['sha']=hashlib.sha256(r.content).hexdigest()
        if cat=='NED':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                tables=list(parse(io.BytesIO(r.content)).iter_tables())
            tab=next(t for t in tables if len(t.fields)>6 and t.array is not None and 'ra' in t.fields[2].name.lower())
            rows=[(str(t[1]),float(t[2]),float(t[3]),str(t[6])) for t in tab.array]
        else:
            p=csv.DictReader(io.StringIO(r.text))
            assert 'main_id' in p.fieldnames,r.text[:75]
            rows=[(t['main_id'],float(t['ra']),float(t['dec']),t['rvz_redshift']) for t in p]
        m['n']=len(rows)
        for name,(x,y,_,_) in targets.items():
            c=SkyCoord(x,y,unit='deg')
            if c.separation(SkyCoord(a,b,unit='deg')).arcsec>angle-3:continue
            best=sorted([(c.separation(SkyCoord(i,j,unit='deg')).arcsec,q,i,j,z) for q,i,j,z in rows])
            d,obj,ra,dec,z=best[0] if best else ('','','','','')
            out.append(dict(target=name,catalog=cat,field=k,within1=sum(t[0]<=1 for t in best),within3=sum(t[0]<=3 for t in best),closest=obj,sep=d,ra=ra,dec=dec,z=z))
    except Exception as e:m['error']=repr(e)[:120]
    print(k,cat,m['n'],m['error'],flush=True)
    return m,out
if __name__=='__main__':
    save('distances.csv',distances())
    with ThreadPoolExecutor(3) as pool:
        p=list(pool.map(pull,jobs()))
    save('prior-log.csv',[m for m,r in p])
    rows=sum([r for m,r in p],[])
    if rows:save('prior-matches.csv',rows)
