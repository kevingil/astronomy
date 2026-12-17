from inventory import *
import io
sys.path.insert(0,'../ab/alma')
import links,cubes
links.cache=cubes.cache=cache
def lookup():
    q="""SELECT proposal_id,obs_id,target_name,s_ra,s_dec,frequency,member_ous_uid,t_exptime,t_min,t_max,obs_release_date,spatial_resolution,frequency_support FROM ivoa.obscore WHERE 1=CONTAINS(POINT('ICRS',36.10993,-47.19147),s_region) AND dataproduct_type='cube' AND science_observation='T'"""
    r=requests.get('https://almascience.eso.org/tap/sync',params=dict(REQUEST='doQuery',LANG='ADQL',QUERY=q,FORMAT='csv'),timeout=55)
    print(r.status_code,r.text[:265],flush=True)
    r.raise_for_status()
    rows=list(csv.DictReader(io.StringIO(r.text)))
    save('alma-query.csv',[dict(url=r.url,sha=hashlib.sha256(r.content).hexdigest(),rows=len(rows))])
    if rows:save('alma.csv',rows)
    return rows

if __name__=='__main__':
    lookup()
