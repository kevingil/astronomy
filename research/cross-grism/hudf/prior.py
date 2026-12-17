from prep import *
def jobs():
    for n in ['0']:
        q=next(r for r in table('trials.csv') if r['id']==n)
        a,b=q['ra'],q['dec']
        yield 'sim'+n,'https://simbad.cfa.harvard.edu/simbad/sim-tap/sync',dict(REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.002))")
        yield 'ned'+n,'https://ned.ipac.caltech.edu/cgi-bin/objsearch',dict(search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=a+'d',lat=b+'d',radius=.12,of='xml_main')
        for i,name in enumerate(['J/A+A/670/A4','J/A+A/608/A2','J/A+A/677/A88','II/338','J/ApJS/214/24']):
            yield 'viz'+str(i),'https://vizier.cds.unistra.fr/viz-bin/asu-tsv',{'-source':name,'-c':a+' '+b,'-c.rs':2.5,'-out.add':'_r','-sort':'_r'}
def get(job):
    name,url,par=job
    row=dict(key=name,url=requests.Request('GET',url,params=par).prepare().url,status='',sha='',error='')
    papers=[]
    try:
        r=requests.get(url,params=par,timeout=75)
        row.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        (folder/name).write_bytes(r.content)
        r.raise_for_status()
    except Exception as e:row['error']=str(e)[:120]
    return row,papers
if __name__=='__main__':
    with ThreadPoolExecutor(3) as pool:out=list(pool.map(get,jobs()))
    store('prior.csv',[t for t,_ in out])
