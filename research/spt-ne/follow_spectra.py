from prior import *
import json
def jobs():
    for name,x,y in [('ACT192',63.55375165,-46.20732676),('ACT200',63.547706,-46.20719),('NE116',62.814926,-48.30896778)]:
        req={'service':'Mast.Caom.Cone','params':{'ra':x,'dec':y,'radius':.0015},'format':'json','pagesize':5000,'page':1}
        yield name+'-mast',make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
        yield name+'-hst',make('https://catalogs.mast.stsci.edu/api/v0.1/hsc/v3/summary.json',ra=x,dec=y,radius=.0015)
        yield name+'-esasky',tap('https://sky.esa.int/esasky-tap/tap/sync',f"SELECT TOP 100 * FROM observations.jwst WHERE 1=CONTAINS(POINT('ICRS',{x},{y}),s_region)")
    yield 'ne-eso2',tap('https://archive.eso.org/tap_obs/sync',"SELECT TOP 100 obs_id,target_name,instrument_name,em_min,em_max FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',62.814926,-48.308968),s_region) AND dataproduct_type IN ('spectrum','cube') AND em_max>9.5e-7")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:
        save(base/'fallback.csv',list(pool.map(fetch,jobs())))
