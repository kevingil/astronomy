"""Stream science cubes into six RAM-resident grids with auditable input hashes."""
from gather import *
from frame import *
from scipy.ndimage import gaussian_filter1d,uniform_filter1d
reg=read('registration.csv')
step=.055
import grid
grid.axis=np.arange(-28,29)*2
warnings.filterwarnings('ignore',module='astropy.wcs')
warnings.filterwarnings('ignore','All-NaN')
data={}
def fetch(j,k):
    t=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{reg[j]["ra"]} {reg[j]["dec"]} 0.00059',BAND=f'{(k-25)*1e-10:.7e} {(k+475)*1e-10:.7e}')
    for n in range(4):
        try:
            r=requests.get(url,timeout=120)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                h=hd[0].header
                raw=' '.join(h[k] for k in h if k.startswith('PROV'))
                assert raw==t['raw']
                w=WCS(hd['DATA'].header)
                a=hd['DATA'].data
                assert w.wcs.ctype[2]=='AWAV'
                v=w.spectral.pixel_to_world_values(np.arange(len(a)))*1e10
                row=dict(j=j,block=t['obs_id'],date=h['DATE-OBS'],raw=raw,start=k,url=url,science=hashlib.sha256(a.tobytes()).hexdigest())
                return row,v,w.celestial,a.astype('f')
        except Exception as e:
            print(j,k,n,str(e)[:110],flush=True)
            if n==3:raise
            time.sleep(4)
def project(j,w,v,a,k):
    y,x=np.mgrid[-28:29,-28:29]*step
    u,q=coords(reg[j],w,x,y)
    assert min(u.min(),q.min(),a.shape[2]-u.max(),a.shape[1]-q.max())>6
    for dim in [2,1]:a=gaussian_filter1d(a,1.7,axis=dim,truncate=3)
    a=np.array([map_coordinates(m,[q,u],order=1) for m in a])
    sm=uniform_filter1d(np.nan_to_num(a),9,axis=0)
    a=gaussian_filter1d(a,1.15,axis=0,truncate=3)-.5*(np.roll(sm,14,axis=0)+np.roll(sm,-14,axis=0))
    z=np.arange(k,k+450,1.25)
    ix=np.searchsorted(v,z)
    assert ix.min()>=19 and ix.max()<len(v)-18
    f=((z-v[ix-1])/(v[ix]-v[ix-1])).astype('f')[:,None,None]
    a=a[ix-1]*(1-f)+a[ix]*f
    a-=np.nanmedian(a,axis=(1,2))[:,None,None]
    s=np.nanmedian(abs(a),axis=(1,2))*1.4826
    norm=np.nanmedian(s)
    s[(s<.15*norm)|(s>5*norm)]=np.nan
    return a/s[:,None,None]
def load(j):
    out=[]
    d=np.empty((3600,57,57),dtype='f')
    for k in range(4800,9300,450):
        row,v,w,a=fetch(j,k)
        g=project(j,w,v,a,k)
        row.update(grid=hashlib.sha256(g.tobytes()).hexdigest(),coverage=np.isfinite(g).mean())
        out.append(row)
        i=round((k-4800)/1.25)
        d[i:i+360]=g
        print(j,k,row['grid'][:9],round(row['coverage'],3),flush=True)
    d[760:1001]=np.nan
    data[j]=d
    return out
def group(ids,stage):
    with ThreadPoolExecutor(3) as p:r=list(p.map(load,ids))
    save('discover.csv' if stage=='early' else 'validate.csv',[t for jobs in r for t in jobs])
