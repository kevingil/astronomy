from euclid import *
def jobs():
    ids=','.join(t['object_id'] for t in read(dest/'opt2-carouselwide_survey'))
    for label,query in [('artifacts',f"SELECT TOP 300 p.planeid,p.productid,p.provenance_name,a.uri,a.producttype,a.contentlength FROM euclid.plane_euclid_dr1 p JOIN euclid.artifact_euclid_dr1 a ON p.planeid=a.planeid WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),p.poly)"),('spectra',f'SELECT TOP 100 * FROM euclid.objectid_spectrafile_association_dr1 WHERE object_id IN ({ids})'),('redshifts',f'SELECT TOP 100 * FROM euclid_dr1_spectro_z_spe_galaxy_candidates_wide_survey WHERE object_id IN ({ids})')]:
        yield label,make(api,REQUEST='doQuery',LANG='ADQL',QUERY=query,FORMAT='csv',MAXREC=10000)
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('wide.csv',list(p.map(grab,jobs())))
