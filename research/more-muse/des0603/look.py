from gather import *
import concurrent.futures
a,b=90.98990,-35.97093
def jobs():
    for name,url in [('simUS','https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'),('simFR','https://simbad.cds.unistra.fr/simbad/sim-tap/sync')]:
        yield name,make(url,REQUEST='doQuery',LANG='ADQL',QUERY=f"SELECT main_id,ra,dec,otype,rvz_redshift,rvz_bibcode FROM basic WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.0015))",FORMAT='csv',MAXREC=10000)
    yield 'ned',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=.09,of='xml_main')
    for tag,host in [('us','vizier.cfa.harvard.edu'),('fr','vizier.cds.unistra.fr')]:
        yield 'viz'+tag,make('https://'+host+'/viz-bin/asu-tsv',**{'-c':f'{a} {b}','-c.rs':3,'-out.max':35,'-out.add':'_r,_RAJ,_DEJ'})
    for key,service,params in [('hstproducts','Products',dict(obsid='87528659,87528661')),('cone','Cone',dict(ra=a,dec=b,radius=.0004))]:
        req=dict(service='Mast.Caom.'+service,params=params,format='json',pagesize=3000,page=1)
        yield key,make('https://mast.stsci.edu/api/v0/invoke',request=json.dumps(req))
    for key,query in [('lens','title "carousel lens" OR fulltext "090.9854"'),('target','fulltext "90.9899" OR fulltext "060357.57" OR fulltext "06:03:57.57"')]:
        yield key,make('https://inspirehep.net/api/literature',q=query,fields='titles,arxiv_eprints,dois',size=100)
    yield 'dr11',make('https://www.legacysurvey.org/viewer/cat.json',ralo=a-.005,rahi=a+.005,declo=b-.005,dechi=b+.005,layer='ls-dr11')
def grab(job):
    key,url=job
    try:
        r=requests.get(url,timeout=85)
        print(key,r.status_code,len(r.content),r.text[:60],flush=True)
        (dest/('opt2-'+key)).write_bytes(r.content)
        return dict(key=key,url=url,status=r.status_code,size=len(r.content),sha=hashlib.sha256(r.content).hexdigest(),error='')
    except Exception as e:return dict(key=key,url=url,status='',size='',sha='',error=str(e)[:200])
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('checks.csv',list(p.map(grab,jobs())))
    for key in ['cone','hstproducts']:
        data=json.loads((dest/('opt2-'+key)).read_bytes())
        assert data['status']=='COMPLETE'
        fields=['obsid','obs_collection','instrument_name','proposal_id','obs_id','filters','dataproduct_type','t_exptime','dataRights'] if key=='cone' else ['productFilename','description','size','dataURI']
        save(key+'.csv',[{k:t[k] for k in fields} for t in data['data']])
