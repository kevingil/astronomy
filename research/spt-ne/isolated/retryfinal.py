from remainder import *
def read(path):
    with open(path) as h:return list(f.csv.DictReader(h))
def run():
    bad=[int(t['field']) for t in read('additional-log.csv') if t['cat']=='SIMBAD' and t['error']]
    logs=[];results=[]
    for first in range(0,len(bad),8):
        indices=bad[first:first+8]
        regions=[(i,*list(pts.values())[i][:2]) for i in indices]
        cond=' OR '.join(f"1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{a},{b},0.003))" for i,a,b in regions)
        url='https://simbad.cds.unistra.fr/simbad/sim-tap/sync?'+f.urllib.parse.urlencode(dict(request='doQuery',lang='adql',format='csv',query='SELECT TOP 500 main_id,ra,dec,rvz_redshift FROM basic WHERE '+cond))
        log=dict(indices=str(indices),url=url,sha='',n='',err='')
        try:
            r=f.requests.get(url,timeout=60)
            r.raise_for_status()
            p=f.csv.DictReader(f.io.StringIO(r.text))
            assert 'main_id' in p.fieldnames
            rows=list(p);assert len(rows)<500
            log.update(n=len(rows),sha=f.hashlib.sha256(r.content).hexdigest())
            for i,a,b in regions:
                sky=f.SkyCoord(a,b,unit='deg')
                l=sorted([(sky.separation(f.SkyCoord(float(t['ra']),float(t['dec']),unit='deg')).arcsec,t['main_id'],t['ra'],t['dec'],t['rvz_redshift']) for t in rows])
                d,obj,ra,dec,z=l[0] if l and l[0][0]<=10.8 else ('','','','','')
                results.append(dict(target=list(pts)[i],catalog='SIMBAD',field=i,within1=sum(t[0]<=1 for t in l),within3=sum(t[0]<=3 for t in l),closest=obj,sep=d,ra=ra,dec=dec,z=z))
        except Exception as e:log['err']=repr(e)[:120]
        logs.append(log)
        print(indices,log['n'],log['err'],flush=True)
    if logs:f.save('retry-log.csv',logs)
    if results:f.save('retry-matches.csv',results)
if __name__=='__main__':run()
