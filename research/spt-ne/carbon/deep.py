from prior95 import *
api='https://irsa.ipac.caltech.edu/TAP/sync'
circle="1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',62.819737,-48.315922,0.0015))"
def jobs95():
    for suf in ['deep_survey','deep_mode','wide_survey','wide_mode','q1']:
        name='euclid_dr1_mer_catalogue_'+suf if suf!='q1' else 'euclid_q1_mer_catalogue'
        yield 'C95-'+suf,tap(api,f"SELECT TOP 100 * FROM {name} WHERE {circle}")
    for suf in ['deep','wide_survey']:
        tab='euclid_dr1_spectro_line_features_spe_line_features_'+suf
        yield 'C95-lin_'+suf,tap(api,f"SELECT TOP 100 * FROM {tab} WHERE {circle}")
        yield 'C95-spec_'+suf,tap(api,f"SELECT TOP 100 * FROM euclid_dr1_spectro_z_spe_galaxy_candidates_{suf} WHERE {circle}")
    yield 'C95-col',tap(api,"SELECT table_name,column_name,datatype,description FROM TAP_SCHEMA.columns WHERE table_name LIKE 'euclid_dr1_spectro%deep'")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('deep.csv',list(p.map(fetch,jobs95())))
