from archive import *
def run():
    query=f"SELECT TOP 30 obs_id,dp_id,access_url,obs_collection,calib_level,obs_publisher_did FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',{ra},{dec}),s_region) AND dataproduct_type='cube'"
    url=tap('https://archive.eso.org/tap_obs/sync',query)
    m=pull(('cube',url))
    if m['err']:m=pull(('cube',tap('https://archive.eso.org/tap_obs/sync',query.replace('dp_id,',''))))
    save('esolog.csv',[m])
if __name__=='__main__':run()
