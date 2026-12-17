from literature import *
import csv
def gather(t):
    code,url,q=t
    link=make(url,REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=q,MAXREC=2000)
    out=dict(key=code,url=link,status='',n='',sha='',error='')
    try:
        r=requests.get(link,timeout=70)
        out.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        assert not r.text.startswith('<')
        rows=list(csv.DictReader(r.text.splitlines()))
        out.update(n=len(rows))
        if rows:save(code+'.csv',rows)
    except Exception as e:out.update(error=str(e)[:85])
    print(code,out['status'],out['n'],out['error'],flush=True)
    return out
def tasks():
    a,b=62.81460,-48.31251
    pos=f"1=CONTAINS(POINT('ICRS',{a},{b}),s_region)"
    eso='https://archive.eso.org/tap_obs/sync'
    yield 'other-eso',eso,f"SELECT TOP 200 obs_id,obs_collection,target_name,instrument_name,dataproduct_type,em_min,em_max,proposal_id,access_url FROM ivoa.ObsCore WHERE {pos} AND dataproduct_type IN ('spectrum','cube')"
    yield 'other-alma','https://almascience.eso.org/tap/sync',f"SELECT TOP 200 proposal_id,target_name,member_ous_uid,frequency_support FROM ivoa.obscore WHERE {pos} AND dataproduct_type='cube'"
    yield 'program',eso,"SELECT TOP 8 prog_id,prog_title,object,ins_mode,dp_id FROM dbo.raw WHERE prog_id LIKE '116.28YT%' AND object LIKE '%0411%'"
    yield 'host-ids','https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',f"SELECT main_id,ra,dec,otype,rvz_redshift,id FROM basic JOIN ident ON basic.oid=ident.oidref WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.004))"
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('spectra.csv',list(p.map(gather,tasks())))
