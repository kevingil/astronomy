from prior95 import *
def more():
    for key,endpoint in [('eso','https://archive.eso.org/tap_obs/sync'),('alma','https://almascience.eso.org/tap/sync')]:
        query=f"SELECT TOP 200 obs_id,obs_collection,proposal_id,target_name,instrument_name,dataproduct_type,em_min,em_max,t_exptime,t_min FROM ivoa.obscore WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),s_region)"
        if key=='alma':query=query.replace('obs_collection,','')
        yield 'C95-'+key,tap(endpoint,query)
    yield 'C95-tables',tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT table_name,description FROM TAP_SCHEMA.tables WHERE table_name LIKE 'euclid%'")
    yield 'C95-tables2',tap('https://irsa.ipac.caltech.edu/TAP/sync',"SELECT table_name,description FROM TAP_SCHEMA.tables WHERE table_name LIKE '%lens%'")
    for name,url in [('usa','https://vizier.cfa.harvard.edu/viz-bin/asu-tsv'),('fr','https://vizier.cds.unistra.fr/viz-bin/asu-tsv')]:
        yield 'C95-viz-'+name,make(url,**{'-c':'62.819737 -48.315922','-c.rs':3,'-out.max':20,'-out.add':'_r,_RAJ,_DEJ','-sort':'_r'})
    yield 'C95-SIM2',tap('https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT main_id,ra,dec,otype,rvz_redshift FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.0015))")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('overlap.csv',list(p.map(fetch,more())))
