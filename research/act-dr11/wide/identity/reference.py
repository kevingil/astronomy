from survey import *
def tests():
    for k,s in [('auxproducts',"SELECT DISTINCT product_type FROM dr1.aux_common WHERE product_type LIKE '%SIR%' OR product_type LIKE '%Sir%'"),('basics',"SELECT DISTINCT product_type FROM dr1.basic_download_data"),('samplelines',"SELECT TOP 3 * FROM dr1.spectro_line_features_spe_line_features_deep"),('sirmodel',"SELECT TOP 10 file_name,file_path FROM dr1.files_table WHERE file_name LIKE 'EUC_SIR%MODEL%'")]:
        yield k,s
    for mode in ['deep','wide']:
        yield 'emit-'+mode, f"""SELECT TOP 300 a.object_id,a.right_ascension AS ra,a.declination AS dec,l.spe_line_id,l.spe_line_central_wl_gf AS wave,l.spe_line_snr_gf AS snr,l.spe_line_flux_gf AS flux,l.spe_line_fwhm_gf AS width,l.spe_line_flag as flag FROM dr1.mer_catalogue_{mode}_survey AS a JOIN dr1.spectro_line_features_spe_line_features_{mode} AS l ON a.object_id=l.object_id WHERE 1=CONTAINS(POINT('ICRS',a.right_ascension,a.declination),CIRCLE('ICRS',{x0},{y0},0.18)) AND l.spe_line_snr_gf>5 ORDER BY l.spe_line_snr_gf DESC"""
    ids=[t['science_frame_oid'] for t in read('frames.csv')]
    yield 'geometry',f"SELECT TOP 1500 sir_science_frame_oid,detector_id,crpix1,crpix2,crval1,crval2 FROM dr1.sir_frame_detectors WHERE sir_science_frame_oid IN ({','.join(ids)})"
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:save('refquery.csv',list(pool.map(getlist,tests())))
