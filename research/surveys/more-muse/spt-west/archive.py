from imaging import fetch
from prepare import *
from prior import tap
def look():
    a,b=gs.a,gs.b
    url='https://sky.esa.int/esasky-tap/tap/sync'
    yield 'jwst-foot.csv',tap(url,f"SELECT TOP 100 obs_id,instrument_name,dataproduct_type,em_min,em_max FROM observations.mv_v_jwst_obs_fdw WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),position_bounds_spoly)")
    yield 'tables.csv',tap(url,"SELECT table_name FROM tap_schema.tables WHERE table_name LIKE '%hst%'")
    yield 'hst-tables.csv',tap('https://hst.esac.esa.int/tap-server/tap/sync',"SELECT table_name FROM tap_schema.tables WHERE table_name LIKE '%obs%'")
    req=dict(service='Mast.Caom.Cone',params=dict(ra=91.9028,dec=-44.8055,radius=.001),format='json',pagesize=1000,page=1)
    yield 'mastcone.json',make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('archive.csv',list(p.map(fetch,look())))
