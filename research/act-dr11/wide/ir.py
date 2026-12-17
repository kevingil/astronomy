from catalog import *
from nearest import coor
def run():
    jobs=[]
    for tab in ('deep_visits','deep_survey','wide_survey'):
        jobs.append(('ir-'+tab,f"SELECT TOP 500 source_id,ra_obj AS ra,dec_obj AS dec,file_name,hdu_index,dith_num FROM dr1.spectra_source_{tab} WHERE 1=CONTAINS(POINT('ICRS',ra_obj,dec_obj),CIRCLE('ICRS',63.5507,-46.208,0.0037))"))
    jobs.append(('irstations',"SELECT TOP 250 table_name FROM TAP_SCHEMA.tables WHERE table_name LIKE '%spectra_source%'"))
    jobs.append(('viscat',"SELECT TOP 500 object_id,right_ascension as ra,declination as dec FROM dr1.mer_catalogue_deep_visits WHERE 1=CONTAINS(POINT('ICRS',right_ascension,declination),CIRCLE('ICRS',63.5507,-46.208,0.0037))"))
    with ThreadPoolExecutor(3) as pool:save('irlog.csv',list(pool.map(getlist,jobs)))
def nearest():
    a=[t for t in read('../../ab/catalog/catalog.csv') if t['field']=='ACT']
    targets=coor(read('early.csv'))
    out=[]
    samples=[(survey,[r for r in a if r['survey']==survey],'id') for survey in sorted(set(r['survey'] for r in a))]
    for k in read('irlog.csv'):
        if k['key']!='irstations' and k['n'] and int(k['n'])>0:
            samples.append((k['key'],read(k['key']+'.csv'),'object_id' if k['key']=='viscat' else 'source_id'))
    for survey,rows,key in samples:
        for i in (0,4,17):
            d,j=cKDTree(coor(rows)).query(targets[i])
            v=rows[j]
            out.append(dict(id=i,survey=survey,dist=d,obj=v[key],ra=v['ra'],dec=v['dec'],z=v.get('z',''),n=len(rows)))
    return out
if __name__=='__main__':
    run()
    save('prior.csv',nearest())
