from visits import *
def getids(name):
    return ','.join(t['object_id'] for t in read('mer-'+name+'.csv') if sep(t['ra'],t['dec'])<1.5)
def more():
    cone=f"CIRCLE('ICRS',{ra:.7f},{dec:.7f},0.0025)"
    for t in ['deep_visits','deep_survey','wide_survey','q1']:
        table='q1.mer_catalogue' if t=='q1' else 'dr1.mer_catalogue_'+t
        sql=f"SELECT TOP 500 object_id,designation,right_ascension as ra,declination as dec,tile_index,segmentation_map_id,parent_id,deblended_flag,segmentation_area,det_quality_flag,flux_vis_2fwhm_aper,basic_download_data_oid FROM {table} WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),{cone})"
        yield 'details-'+t,tap(eas,sql)
    for t in ['deep_visits','deep_survey','wide_survey']:
        yield 'morph-'+t,tap(eas,f"SELECT TOP 50 * FROM dr1.mer_morphology_{t} WHERE object_id IN ({getids(t)})")
    for tab in ['phz_photo_z','spectro_z_spe_galaxy_candidates','spectro_z_spe_classification']:
        yield tab,tap(eas,f"SELECT TOP 100 * FROM dr1.{tab}_deep_visits WHERE object_id IN ({getids('deep_visits')})")
    yield 'spec-visits',tap(eas,f"SELECT TOP 200 source_id,ra_obj AS ra,dec_obj AS dec,file_name,hdu_index,dith_num FROM dr1.spectra_source_deep_visits WHERE 1=CONTAINS(POINT('ICRS',ra_obj,dec_obj),{cone})")
    yield 'seg',tap(eas,'SELECT TOP 100 * FROM dr1.mer_segmentation_map WHERE tile_index=101284308')
    yield 'seg-q1',tap(eas,'SELECT TOP 100 * FROM q1.mer_segmentation_map WHERE tile_index=101284308')
    for survey in ['q1','dr1']:
        yield 'plane-'+survey,tap('https://irsa.ipac.caltech.edu/TAP/sync',f"SELECT TOP 600 productid,creatorid,dataproducttype,provenance_name FROM euclid.plane_euclid_{survey} WHERE 1=CONTAINS(POINT('ICRS',{ra},{dec}),poly)")
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('details.csv',list(pool.map(fetch,more())))
