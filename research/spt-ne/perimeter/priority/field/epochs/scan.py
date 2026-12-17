from inspectframe import *
import warnings,time
from astropy.coordinates import SkyCoord
from astropy import units as u
warnings.filterwarnings('ignore',category=fits.verify.VerifyWarning)
def padding(n):return (n+2879)//2880*2880
def metadata(b,start):
    g=fits.Header.fromstring(b[start:])
    i=start+len(g.tostring())
    assert g['EXTNAME']=='LDAC_IMHEAD'
    h=fits.Header.fromstring(b[i:i+g['NAXIS1']])
    j=i+padding(g['NAXIS1'])
    table=fits.Header.fromstring(b[j:])
    assert table['EXTNAME']=='LDAC_OBJECTS'
    return h,table,j+len(table.tostring())
def dtype(g):
    size=dict(D=8,E=4,J=4,I=2,B=1,K=8,A=1,L=1)
    offset=0;names=[];types=[];off=[]
    for i in range(1,g['TFIELDS']+1):
        name,form=g['TTYPE'+str(i)],g['TFORM'+str(i)]
        c=form[-1];n=int(form[:-1] or '1')
        if n==1 and c in 'DEJIKB':
            names.append(name);types.append('>'+('f' if c in 'DE' else 'i')+str(size[c]));off.append(offset)
        offset+=size[c]*n
    assert offset==g['NAXIS1']
    return np.dtype(dict(names=names,formats=types,offsets=off,itemsize=offset))
def near(d):
    return np.hypot((d['ALPHA_J2000']-ra)*2394,(d['DELTA_J2000']-dec)*3600)
def analyze(d,name):
    a=near(d);out=[]
    for i in np.where(a<15)[0]:
        t=d[i]
        q={c:t[c].item() for c in ['NUMBER','ALPHA_J2000','DELTA_J2000','ALPHAWIN_J2000','DELTAWIN_J2000','X_IMAGE','Y_IMAGE','SNR_WIN','MAG_AUTO','MAGERR_AUTO','FLAGS','FLAGS_WIN','FWHM_IMAGE','ELLIPTICITY','SNR']}
        out.append(dict(name=name,**q))
    return out
def scan(t):
    url=address(t)
    row=dict(obs=t['obs'],name=t['name'],url=url,n='',length='',sha='',total='',k='',err='')
    out=[]
    try:
        with requests.get(url,stream=True,timeout=95) as r:
            r.raise_for_status()
            print(t['obs'],r.status_code,r.headers.get('Content-Length'),flush=True)
            assert r.status_code==200
            h=hashlib.sha256()
            n=0;data=b'';g=None;k=0
            for part in r.iter_content(4*1024**2):
                h.update(part);n+=len(part)
                data+=part
                if g is None:
                    p=fits.Header.fromstring(data[:256000])
                    head,g,off=metadata(data[:256000],len(p.tostring()))
                    dt=dtype(g)
                    data=data[off:]
                    row['total']=g['NAXIS2']
                m=min(len(data)//dt.itemsize,g['NAXIS2']-k)
                if m:
                    d=np.frombuffer(data,dt,count=m)
                    out+=analyze(d,t['name'])
                    data=data[m*dt.itemsize:]
                    k+=m
            row.update(n=k,length=n,sha=h.hexdigest(),k=len(out))
            assert k==g['NAXIS2'] and len(data)<2880
    except Exception as e:row['err']=repr(e)[:220]
    print(t['obs'],row['n'],row['k'],row['err'],flush=True)
    return row,out
def run(start,end):
    ts=[t for t in read('overlap.csv') if t['kind']=='VIS_STA_CATALOG'][start:end]
    out=[];meta=[]
    with ThreadPoolExecutor(2) as pool:
        for m,r in pool.map(scan,ts):
            out.extend(r);meta.append(m)
            save(f'scans-{start}.csv',meta)
            if out:save(f'entries-{start}.csv',out)
if __name__=='__main__':run(*map(int,sys.argv[1:]))
