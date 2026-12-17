from datalab import *
def south():
    jobs=['coadd_object_id,mag_auto_g,mag_auto_r,mag_auto_i','coadd_object_id,dnf_z,dnf_zn,dnf_zsigma','coadd_object_id,mag_auto_g,mag_auto_r,mag_auto_i,dnf_z,dnf_zn,dnf_zsigma,bdf_t','quick_object_id,mag_psf_g,mag_psf_r,mag_psf_i','quick_object_id,z,zerr,z_median,zspec']
    out=[]
    for table,cols in zip(tables,jobs):
        k=table.split('.')[1]
        m,rows=sql(k,'SELECT ra,dec,'+cols+' FROM '+table+' WHERE q3c_radial_query(ra,dec,62.811,-48.315,0.012)')
        if rows:save('cone-'+k+'.csv',rows)
        out.append(m)
        save('survey3.csv',out)
def phot():
    out=[]
    for table in ['nsc_dr2.meas','nsc_dr2.object','nsc_dr2.exposure','nsc_dr2.source','nsc_dr3.object','nsc_dr3.meas']:
        a,r=sql(table,'SELECT * FROM '+table+' LIMIT 1')
        out.append(a)
        if r:save('names-'+table+'.csv',[dict(col=k) for k in r[0]])
    save('nsc-meta.csv',out)
if __name__=='__main__':south();phot()
