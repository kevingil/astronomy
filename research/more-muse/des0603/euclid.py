from look import *
api='https://irsa.ipac.caltech.edu/TAP/sync'
def jobs():
    for name,x,y in [('carousel',a,b),('erass',75.372854,-7.551586)]:
        circle=f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{x},{y},0.0015))"
        for s in ['wide_survey','deep_survey','q1']:
            tab='euclid_dr1_mer_catalogue_'+s if s!='q1' else 'euclid_q1_mer_catalogue'
            yield name+s,make(api,REQUEST='doQuery',LANG='ADQL',QUERY=f"SELECT TOP 100 * FROM {tab} WHERE {circle}",FORMAT='csv')
        yield name+'plane',make(api,REQUEST='doQuery',LANG='ADQL',QUERY=f"SELECT TOP 100 productid,creatorid,dataproducttype,energy_bandpassname,provenance_name FROM euclid.plane_euclid_dr1 WHERE 1=CONTAINS(POINT('ICRS',{x},{y}),poly)",FORMAT='csv')
    yield 'alma',make('https://almascience.eso.org/tap/sync',REQUEST='doQuery',LANG='ADQL',QUERY=f"SELECT TOP 100 obs_id,proposal_id,target_name,s_ra,s_dec,band_list FROM ivoa.obscore WHERE 1=CONTAINS(POINT('ICRS',{a},{b}),s_region)",FORMAT='csv')
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('euclid.csv',list(p.map(grab,jobs())))
