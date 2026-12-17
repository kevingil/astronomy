from spectra import *
from priority import catalog
def retry():
    a,b=62.8146,-48.31251
    job=('ned-wide',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=.32,of='xml_main'))
    todo=[('sim-other','https://simbad.cds.unistra.fr/simbad/sim-tap/sync',list(tasks())[-1][2]),('prog-other','https://archive.eso.org/tap_obs/sync',"SELECT TOP 3 prog_id,prog_title,object,ins_mode FROM dbo.raw WHERE prog_id='116.28YT.001'"),('eso-other','https://archive.eso.org/tap_obs/sync',"SELECT TOP 100 obs_id,instrument_name,proposal_id,target_name,dataproduct_type FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',62.814962,-48.313324),s_region) AND dataproduct_type IN ('spectrum','cube')")]
    with ThreadPoolExecutor(2) as pool:
        p=pool.submit(catalog,job)
        data=list(pool.map(gather,todo))
        res,rows=p.result()
        if rows:save('ned-wide.csv',rows)
        save('retried.csv',[*data,res])
if __name__=='__main__':retry()
