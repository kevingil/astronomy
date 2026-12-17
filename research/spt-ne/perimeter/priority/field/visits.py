from archives import *
eas='https://eas.esac.esa.int/tap-server/tap/sync'
def jobs():
    pos=f"POINT('ICRS',{ra:.7f},{dec:.7f})"
    cone=f"CIRCLE('ICRS',{ra:.7f},{dec:.7f},0.0025)"
    for t in ['deep_visits','deep_survey','wide_survey','deep_mode','wide_mode','q1']:
        table='q1.mer_catalogue' if t=='q1' else 'dr1.mer_catalogue_'+t
        sql=f"SELECT TOP 500 object_id,right_ascension as ra,declination as dec, parent_id,deblended_flag FROM {table} WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),{cone})"
        yield 'mer-'+t,tap(eas,sql)
    for t in ['mer_catalogue_deep_visits','mer_final_catalogue','mer_segmentation_map','spectra_source_deep_visits','mer_morphology_deep_survey']:
        yield 'meta-'+t,tap(eas,f"SELECT TOP 600 column_name,description FROM TAP_SCHEMA.columns WHERE table_name='dr1.{t}'")
    yield 'jwst',tap('https://sky.esa.int/esasky-tap/tap/sync',f"SELECT TOP 100 obs_id,instrument_name,dataproduct_type,em_min,em_max FROM observations.mv_v_jwst_obs_fdw WHERE 1=CONTAINS({pos},position_bounds_spoly)")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('visits.csv',list(pool.map(fetch,jobs())))
