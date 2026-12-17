from assign import *
import requests,io
def chunk(url,off,n):
    with requests.get(url,headers={'Range':f'bytes={off}-{off+n-1}'},stream=True,timeout=54) as r:
        assert r.status_code==206 and r.headers['Content-Range'].startswith(f'bytes {off}-{off+n-1}/'),(r.status_code,r.headers.get('Content-Range'))
        assert len(r.content)==n
        return r.content
def header(b):
    g=fits.Header.fromstring(b)
    offset=len(g.tostring())
    h=fits.Header.fromstring(b[offset:])
    assert h['EXTNAME']=='LDAC_IMHEAD'
    offset+=len(h.tostring())+((h['NAXIS1']+2879)//2880)*2880
    return fits.Header.fromstring(b[offset:])
def test(t):
    a=next(v for i in (0,1) for v in read(epochs/f'ranges-{i}.csv') if t['name']==v['name'])
    center=next(int(q['row']) for i in (0,1) for q in read(epochs/f'nearby-{i}.csv') if q['obs']==t['obs'] and q['target']=='242')
    start=max(center-7500,1)
    n=min(15001,int(t['n'])+1-start)
    first=int(a['offset'])+(start-int(a['row1']))*int(a['size'])
    m=dict(obs=t['obs'],name=t['name'],start=start,n=n,sha='',error='')
    rows=[]
    try:
        b=chunk(t['url'],0,172800)
        assert hashlib.sha256(b).hexdigest()==a['sha_head']
        h=header(b)
        size=n*h['NAXIS1']
        data=b''.join(chunk(t['url'],first+i,min(size-i,7500000)) for i in range(0,size,7500000))
        m['sha']=hashlib.sha256(data).hexdigest()
        h['NAXIS2']=n
        buf=fits.PrimaryHDU().header.tostring().encode()+h.tostring().encode()+data+b'\0'*(-len(data)%2880)
        with fits.open(io.BytesIO(buf)) as f:
            d=f[1].data
            x=pos(d['ALPHA_J2000'],d['DELTA_J2000'])
            for i in (379,318,15,108,129,246):
                r=read('results.csv')[i]
                p=pos(r['ra'],r['dec'])+(np.array([.21,.04]) if i==379 else 0)
                dist=np.linalg.norm(x-p,axis=1)
                j=dist.argmin()
                rows.append(dict(obs=t['obs'],id=i,number=int(d['NUMBER'][j]),dist=dist[j],count=int(sum(dist<8)),ra=d['ALPHA_J2000'][j],dec=d['DELTA_J2000'][j],flags=int(d['FLAGS'][j]),snr=d['SNR_WIN'][j]))
    except Exception as e:m['error']=repr(e)[:100]
    print(m['obs'],m['error'],[round(q['dist'],2) for q in rows[:2]],flush=True)
    return m,rows
if __name__=='__main__':
    t=[t for i in (0,1,2) for t in read(epochs/f'scans-{i}.csv') if not t['err']]
    meta=[];out=[]
    with ThreadPoolExecutor(3) as pool:
        for m,rows in pool.map(test,t):
            meta.append(m);out+=rows
            save('requests.csv',meta)
            if out:save('stacks.csv',out)
