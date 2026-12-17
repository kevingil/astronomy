from photometry import *
tables=['delve_dr3.coadd_objects','delve_dr3.decade_shear','des_dr2.y6_gold','delve_dr2.objects','delve_dr2.photoz']
def sql(key,q):
    url=requests.Request('GET','https://datalab.noirlab.edu/query/query',params={'sql':q,'ofmt':'csv','async':'False'}).prepare().url
    m=dict(key=key,url=url,status='',sha='',n='',error='')
    rows=[]
    try:
        # Public anonymous mode from astro-datalab 2.24.0 dl.Util. No account required.
        r=requests.get(url,headers={'X-DL-AuthToken':'anonymous.0.0.anon_access'},timeout=38)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        assert r.ok and not r.text.lower().startswith(('error','<','exception')),r.text[:180]
        rows=list(csv.DictReader(io.StringIO(r.text)))
        m['n']=len(rows)
        print(key,r.text[:168],flush=True)
    except Exception as e:m['error']=str(e)[:155];print(key,m['error'],flush=True)
    return m,rows
def get():
    m=[]
    for t in tables:
        a,r=sql(t,'SELECT * FROM '+t+' LIMIT 1')
        m.append(a)
        if r:save('names-'+t+'.csv',[dict(col=k) for k in r[0]])
        elif not a['n']:break
    save('public-schema.csv',m)
if __name__=='__main__':get()
