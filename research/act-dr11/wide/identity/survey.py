from maps import *
from matplotlib.path import Path as Polygon
def candidates():
    ids=next(t['observation_id_list'] for t in read('../visits.csv') if t['processing_mode']=='DEEP').split()
    a=",".join("'"+i+"'" for i in ids)
    sql=f"SELECT TOP 400 observation_id,science_frame_oid,file_name,file_path,checksum,fov FROM dr1.sir_science_frame WHERE observation_id IN ({a})"
    path=url('https://eas.esac.esa.int/tap-server/tap/sync',REQUEST='doQuery',LANG='ADQL',FORMAT='csv',QUERY=sql)
    r=requests.get(path,timeout=60);r.raise_for_status()
    rows=list(csv.DictReader(io.StringIO(r.text)))
    out=[]
    for t in rows:
        f=np.array([float(n) for n in t.pop('fov').strip('()').split(',')]).reshape(-1,2)
        if Polygon(f).contains_point([x0,y0]):
            out.append(t)
    save('sirquery.csv',[dict(url=path,sha=hashlib.sha256(r.content).hexdigest(),n=len(rows),inside=len(out))])
    print(len(rows),len(out),flush=True)
    save('frames.csv',out)
def dataurl(t):
    return url('https://eas.esac.esa.int/sas-dd/data',TAPCLIENT='ASTROQUERY',RELEASE='dr1',FILE_NAME=t['file_name'],RETRIEVAL_TYPE='FILE')
def chunk(t,o,n):
    with requests.get(dataurl(t),headers={'Range':f'bytes={o}-{o+n-1}'},stream=True,timeout=70) as r:
        assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {o}-{o+n-1}/'),(r.status_code,r.headers.get('Content-Range'))
        b=r.content
        assert len(b)==n
        return b
def hdr(b,off=0):
    i=next(i for i in range(off,len(b),80) if b[i:i+8]==b'END     ')
    end=(i//2880+1)*2880
    return fits.Header.fromstring(b[off:end]),end
def inspect():
    t=read('frames.csv')[0]
    b=chunk(t,0,288000)
    p,i=hdr(b);q,j=hdr(b,i)
    print(t['file_name'],i,j)
    print('primary',list(p)[:90])
    print('data',list(q)[:130])
    Path('primary.txt').write_text(p.tostring(sep='\n',padding=False))
    Path('extension.txt').write_text(q.tostring(sep='\n',padding=False))
if __name__=='__main__':candidates();inspect()
