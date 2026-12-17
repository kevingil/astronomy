from deep import *
def meta():
    for tbl in ['euclid.objectid_spectrafile_association_dr1','euclid.observation_euclid_dr1','euclid.plane_euclid_dr1','euclid.artifact_euclid_dr1']:
        yield 'C95-schema-'+tbl.split('.')[1].split('_')[0],tap(api,f'SELECT TOP 1 * FROM {tbl}')
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('metadata.csv',list(p.map(fetch,meta())))
