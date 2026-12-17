"""Look for independently acquired near-infrared spectra covering potential counterparts."""
from prior import *

def requests_for_field():
    for name,x,y in [('ACT192',63.55375165,-46.20732676),('ACT200',63.547706,-46.20719),('NE116',62.814926,-48.30896778)]:
        spatial=f"1=CONTAINS(POINT('ICRS',{x},{y}),s_region)"
        yield name+'-ESO',tap('https://archive.eso.org/tap_obs/sync',f"SELECT TOP 100 obs_id,target_name,instrument_name,dataproduct_type,em_min,em_max,access_url FROM ivoa.ObsCore WHERE {spatial} AND dataproduct_type IN ('spectrum','cube') AND em_max>9.5e-7")
        yield name+'-ALMA',tap('https://almascience.eso.org/tap/sync',f"SELECT TOP 100 proposal_id,target_name,member_ous_uid,frequency_support FROM ivoa.obscore WHERE {spatial} AND dataproduct_type='cube'")
        yield name+'-JWST',tap('https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync',f"SELECT TOP 100 o.proposal_id,o.instrument_name,p.productID,p.dataProductType FROM caom2.Plane p JOIN caom2.Observation o ON p.obsID=o.obsID WHERE o.collection='JWST' AND 1=CONTAINS(POINT('ICRS',{x},{y}),p.position_bounds)")
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        save(base/'footprints.csv',list(pool.map(fetch,requests_for_field())))
