from prior import *
def jobs():
    for name,x,y in [('ACT192',63.55375165,-46.20732676),('ACT200',63.547706,-46.20719),('NE116',62.814926,-48.30896778),('NE84',62.804145,-48.317131)]:
        yield name+'-esa-poly',tap('https://sky.esa.int/esasky-tap/tap/sync',f"SELECT TOP 100 obs_id,instrument_name,dataproduct_type,em_min,em_max FROM observations.mv_v_jwst_obs_fdw WHERE 1=CONTAINS(POINT('ICRS',{x},{y}),position_bounds_spoly)")
        yield name+'-esa-near',tap('https://sky.esa.int/esasky-tap/tap/sync',f"SELECT TOP 100 obs_id,instrument_name,dataproduct_type,s_ra,s_dec FROM observations.mv_v_jwst_obs_fdw WHERE 1=CONTAINS(POINT('ICRS',s_ra,s_dec),CIRCLE('ICRS',{x},{y},0.12))")
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        save(base/'esasky-poly.csv',list(pool.map(fetch,jobs())))
