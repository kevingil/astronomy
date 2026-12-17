from archive import *
import bz2
def request(t):
    name,md5=t
    url='https://archive.gemini.edu/file/'+name
    m=dict(file=name,url=url,status='',sha='',md5='',size='',ext='',error='')
    try:
        r=requests.get(url,timeout=60)
        m.update(status=r.status_code,sha=hashlib.sha256(r.content).hexdigest())
        r.raise_for_status()
        d=bz2.decompress(r.content) if r.content.startswith(b'BZh') else r.content
        m.update(md5=hashlib.md5(d).hexdigest(),size=len(d))
        if md5:assert md5==m['md5']
        with fits.open(io.BytesIO(d)) as h:
            m['ext']=' '.join(str(i.name) for i in h)
            for i in h:
                if isinstance(i,fits.BinTableHDU):
                    print(name,i.name,i.columns.names[:32],len(i.data),flush=True)
                    data=[{k:str(q[k]) for k in i.columns.names} for q in i.data]
                    if data and len(data)<200:save(name[:-5]+'-table.csv',data)
            if md5:
                f=h[0].header
                print(name,[(k,f[k]) for k in ['PA','MASKNAME','CENTWAVE','GRATING','RA','DEC','POFFSET','QOFFSET'] if k in f],flush=True)
    except Exception as e:m['error']=repr(e)[:156]
    print(name,m['status'],m['size'],m['ext'],m['error'][:30],flush=True)
    return m
def run():
    ts=[(k+'.fits',None)for k in ['GS2012BQ059-15','GS2012BQ059-16']]+[(t['name'],t['data_md5']) for t in read('gemini.csv') if t['observation_class']=='science']
    with ThreadPoolExecutor(2) as pool:save('masks.csv',list(pool.map(request,ts)))
if __name__=='__main__':run()
