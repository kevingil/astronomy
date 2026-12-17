from cones import *
def extra():
    jobs=[]
    for t,key,u,v,cols in [('ext.viking_dr5','viking','raj2000','dej2000','sourceID'),('ext.kids_dr4p1','kids','RAJ2000','DECJ2000','ID'),('ext.spec_ozssy1','ozss','ra','dec','spectrum_id,z'),('ext.spec_2dflens','2dflens','raj2000','dej2000','id,z'),('ext.spec_2dfgrs','2df','raj2000','dej2000','name,z_helio'),('ext.spec_6dfgs','6df','raj2000','dej2000','edr_id'),('ext.galex_guvcat_ais','galex','ra','dec','objid'),('ext.atlas_dr4','atlas','ra2000','dec2000','sourceID')]:
        jobs.append((key,sm,f"SELECT {u},{v},{cols} FROM {t} WHERE 1=CONTAINS(POINT('ICRS',{u},{v}),CIRCLE('ICRS',62.811,-48.315,0.021))"))
    gather(jobs,'survey2')
def dl():
    m=[]
    for t in ['delve_dr3.coadd_objects','delve_dr3.decade_shear','des_dr2.y6_gold','delve_dr2.objects','delve_dr2.photoz']:
        a,r=query((t,noir,"SELECT column_name FROM TAP_SCHEMA.columns WHERE table_name='"+t+"'"))
        m.append(a)
        if r:save(t+'.csv',r)
    save('dlmeta.csv',m)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda f:f(),[extra,dl]))
