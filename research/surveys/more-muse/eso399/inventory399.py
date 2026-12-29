from gather import *
sys.path.append('../preflight')
from lit import query
import csv
def lookup(job):
    label,service,sql=job
    url=make(service,REQUEST='doQuery',LANG='ADQL',QUERY=sql,FORMAT='csv',MAXREC=10000)
    r=requests.get(url,timeout=90)
    print(label,r.status_code,len(r.content),r.text[:110],flush=True)
    if r.ok and not r.text.startswith('<'):
        (dest/(label+'.csv')).write_bytes(r.content)
    return dict(key=label,url=url,status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
if __name__=='__main__':
    eso='https://archive.eso.org/tap_obs/sync'
    jobs=[('names','https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT TOP 200 main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{alpha},{delta},0.011))"),
          ('extra',eso,f"SELECT TOP 150 obs_id,obs_collection,target_name,proposal_id,dataproduct_type,access_url,t_min,t_max,t_exptime,s_ra,s_dec FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',{alpha},{delta}),s_region)")]
    for p in sorted({t['proposal_id'] for t in cubes.blocks}):
        jobs.append((p,eso,f"SELECT TOP 2 prog_id,pi_coi,prog_title,object,ins_mode FROM dbo.raw WHERE prog_id='{p}'"))
    with ThreadPoolExecutor(2) as pool:save('queries.csv',list(pool.map(lookup,jobs)))
    t,items=query(('eso','fulltext "ESO 399-20" OR fulltext "ESO399-20" OR fulltext "ESO 399-G020" OR fulltext "ESO 399-G20" OR fulltext "114.27MY"'))
    save('lit.csv',[t])
    if items:save('papers.csv',items)
