from gather import *
a,b=sky(-1.95+.565,2.08+1.62)
def jobs():
    for tag,host in [('us','vizier.cfa.harvard.edu'),('fr','vizier.cds.unistra.fr')]:
        yield 'viz'+tag,make('https://'+host+'/viz-bin/asu-tsv',**{'-c':f'{a} {b}','-c.rs':1.1,'-out.max':40,'-out.add':'_r,_RAJ,_DEJ'})
    yield 'ned',make('https://ned.ipac.caltech.edu/cgi-bin/objsearch',search_type='Near Position Search',in_csys='Equatorial',in_equinox='J2000.0',lon=str(a)+'d',lat=str(b)+'d',radius=.02,of='xml_main')
    host='https://simbad.cfa.harvard.edu/simbad/sim-tap/sync'
    for key,q in [('idents',"SELECT id FROM ident JOIN basic ON oidref=oid WHERE main_id='MCG-06-44-017'"),('refs',"SELECT DISTINCT bibcode,title FROM ref JOIN has_ref ON oidref=ref.oid JOIN basic ON basic.oid=oidbibref WHERE main_id='MCG-06-44-017'")]:
        yield key,make(host,REQUEST='doQuery',LANG='ADQL',QUERY=q,FORMAT='csv',MAXREC=3000)
    for j,term in enumerate(['"ESO 399-20" MUSE','"ESO 399-20" HII','"ESO 399-20" ionized gas','"MCG-06-44-017" MUSE']):
        yield 'oa'+str(j),make('https://api.openalex.org/works',search=term,select='title,doi,publication_year',per_page=50)
def grab(job):
    key,url=job
    try:
        r=requests.get(url,timeout=85)
        print(key,r.status_code,len(r.content),r.text[:60],flush=True)
        (dest/('opt2-'+key)).write_bytes(r.content)
        return dict(key=key,url=url,status=r.status_code,size=len(r.content),sha=hashlib.sha256(r.content).hexdigest(),error='')
    except Exception as e:return dict(key=key,url=url,status='',size='',sha='',error=str(e)[:200])
if __name__=='__main__':
    with ThreadPoolExecutor(3) as p:save('north-queries.csv',list(p.map(grab,jobs())))
