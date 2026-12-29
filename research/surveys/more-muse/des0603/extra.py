from look import *
if __name__=='__main__':
    query=f"SELECT TOP 500 obs_id,obs_collection,target_name,proposal_id,dataproduct_type,access_url,t_min,t_max,t_exptime,s_ra,s_dec FROM ivoa.ObsCore WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),s_region)"
    url=make('https://archive.eso.org/tap_obs/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=query)
    r=grab(('eso',url))
    save('extra-query.csv',[r])
    save('extra.csv',read(dest/'opt2-eso'))
