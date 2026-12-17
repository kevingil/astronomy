from extras import *
def spectra():
    q=read('img-q1-phz_photo_z.csv')[0]['object_id']
    for t in ['spectro_zcatalog_spe_galaxy_candidates','spectro_zcatalog_spe_classification','spe_lines_line_features','spectro_zcatalog_spe_quality']:
        yield 'q1-'+t,tap('https://irsa.ipac.caltech.edu/TAP/sync',f'SELECT TOP 100 * FROM euclid_q1_{t} WHERE object_id={q}')
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('q1.csv',list(pool.map(fetch,spectra())))
