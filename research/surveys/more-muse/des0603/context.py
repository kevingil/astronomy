from gather import *
def run(job):
    label,host,q=job
    url=make(host,REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q)
    r=requests.get(url,timeout=90)
    print(label,r.status_code,r.text[:180],flush=True)
    if r.ok:(dest/(label+'.csv')).write_bytes(r.content)
    return dict(label=label,url=url,code=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
if __name__=='__main__':
    eso='https://archive.eso.org/tap_obs/sync'
    jobs=[('products',eso,"SELECT TOP 100 obs_id,obs_collection,target_name,proposal_id,dataproduct_type,access_url FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',75.372875,-7.5517525),s_region) AND dataproduct_type IN ('spectrum','cube')"),('prop',eso,"SELECT TOP 5 * FROM dbo.raw WHERE prog_id='114.27K4.001'"),('lens',eso,"SELECT TOP 5 * FROM dbo.raw WHERE prog_id='114.27CU.001'"),('names','https://simbad.cds.unistra.fr/simbad/sim-tap/sync',"SELECT TOP 150 main_id,ra,dec,otype,rvz_redshift FROM basic WHERE CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',90.987398,-35.969564,0.010))=1")]
    with ThreadPoolExecutor(2) as p:save('context.csv',list(p.map(run,jobs)))
