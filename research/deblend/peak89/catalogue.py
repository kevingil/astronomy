"""Look for source-level matches in the full Euclid releases and older catalogues."""
import sys,io,csv
sys.path.insert(0,'..')
sys.path.insert(0,'../../spt-ne')
from positions import *
from prior import make
a,b=62.814961776116995,-48.313323755062875
cos=np.cos(np.deg2rad(b))
def rel(u,v):return (a-u)*3600*cos,(v-b)*3600
def query(t):
    key,link=t
    out=dict(name=key,url=link,status='',sha='',rows='',error='')
    items=[]
    try:
        r=requests.get(link,timeout=65)
        out.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        rows=list(csv.DictReader(r.text.splitlines()))
        assert r.text.startswith(('object_id,','objectid,','id,','source_id,','main_id,','"object_id"','ra,'))
        for row in rows:
            ra,dec=float(row['ra']),float(row['dec'])
            x,y=rel(ra,dec)
            items.append(dict(survey=key,id=next(row[k] for k in ['object_id','main_id','source_id','id'] if k in row),ra=ra,dec=dec,sep=np.hypot(x,y),flux=row.get('flux_vis_2fwhm_aper',''),z=row.get('rvz_redshift','')))
        out['rows']=len(items)
    except Exception as e:out['error']=str(e)[:119] or 'Unexpected table format'
    print(key,out['status'],out['rows'],out['error'],flush=True)
    return out,items
def jobs():
    pos=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.005))"
    for suffix in ['q1','deep_mode','wide_mode','deep_survey','wide_survey']:
        table='euclid_dr1_mer_catalogue_'+suffix if suffix!='q1' else 'euclid_q1_mer_catalogue'
        yield suffix,make('https://irsa.ipac.caltech.edu/TAP/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=f'SELECT TOP 1000 object_id,ra,dec,flux_vis_2fwhm_aper FROM {table} WHERE {pos}')
    for key,base,expr in [('gaia','https://gea.esac.esa.int/tap-server/tap/sync','source_id,ra,dec FROM gaiadr3.gaia_source'),('simbad','https://simbad.cfa.harvard.edu/simbad/sim-tap/sync','main_id,ra,dec,rvz_redshift FROM basic')]:
        yield key,make(base,REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=f'SELECT TOP 1000 {expr} WHERE {pos}')
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:data=list(pool.map(query,jobs()))
    save('requests.csv',[t for t,_ in data])
    rows=[r for _,g in data for r in g]
    if rows:save('nearby.csv',sorted(rows,key=lambda t:t['sep']))
