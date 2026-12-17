from photometry import *
def run():
    jobs=[]
    for t,key,u,v,cols in [('ext.des_dr2','des','ra','dec','coadd_object_id'),('dr4.master','skymapper','raj2000','dej2000','object_id,r_psf'),('ext.vhs_dr6','vhs','ra','dec','sourceID,jAperMag3,ksAperMag3'),('ext.spec_ozdes_dr2','ozdes','raj2000','dej2000','OzDES_ID,z'),('ext.catwise2020','wise','ra','dec','source_name')]:
        jobs.append((key,sm,f"SELECT {u},{v},{cols} FROM {t} WHERE 1=CONTAINS(POINT('ICRS',{u},{v}),CIRCLE('ICRS',62.811,-48.315,0.021))"))
    jobs.append(('extra',sm,"SELECT table_name,column_name FROM TAP_SCHEMA.columns WHERE table_name IN ('ext.spec_ozssy1','ext.splus_dr3','ext.kids_dr4p1','ext.spec_2dflens','ext.atlas_dr4','ext.viking_dr5','ext.spec_6dfgs','ext.spec_2dfgrs','ext.galex_guvcat_ais')"))
    gather(jobs,'survey1')
def gather(jobs,tag):
    with ThreadPoolExecutor(3) as pool:
        meta=[]
        for m,rows in pool.map(query,jobs):
            meta.append(m)
            if rows:save('cone-'+m['key']+'.csv',rows)
        save(tag+'.csv',meta)
if __name__=='__main__':run()
