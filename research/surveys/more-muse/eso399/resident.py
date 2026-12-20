"""Stream science cubes into six RAM-resident grids with auditable input hashes."""
from gather import *
import time,warnings
import grid
grid.axis=np.arange(-46,47)*2
warnings.filterwarnings('ignore',module='astropy.wcs')
warnings.filterwarnings('ignore','All-NaN')
cubes.blocks+=read('bid.csv')
offsets=read('registration.csv')
data={}
def fetch(j,k):
    t=cubes.blocks[j]
    off=offsets[j]
    ra,dec=sky(-float(off['dx'])*.2,-float(off['dy'])*.2)
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{ra} {dec} 0.00635',BAND=f'{(k-25)*1e-10:.7e} {(k+325)*1e-10:.7e}')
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
def load(j):
    out=[]
    d=np.empty((3600,93,93),dtype='f')
    for k in [6900]+[n for n in range(4800,9300,300) if n!=6900]:
        row,v,w,a=fetch(j,k)
        off=offsets[j]
        assert float(off['corr'])>.45
        xy=np.array(w.all_world2pix(gs.a,gs.b,0))-[float(off['dx']),float(off['dy'])]
        assert min(xy)>92 and max(xy)<135
        expected=np.arange(k,k+300,1.25)
        ix=np.searchsorted(v,expected)
        assert ix.min()>=19 and ix.max()<len(v)-18
        f=((expected-v[ix-1])/(v[ix]-v[ix-1])).astype('f')[:,None,None]
        raw=grid.filter_cube(a,xy)
        g=raw[ix-1]*(1-f)+raw[ix]*f
        row.update(grid=hashlib.sha256(g.tobytes()).hexdigest())
        out.append(row)
        i=round((k-4800)/1.25)
        d[i:i+240]=g
        print(j,k,row['grid'][:9],flush=True)
    y,x=np.meshgrid(grid.axis*.2,grid.axis*.2,indexing='ij')
    for a,b,r in [(-1.95,2.08,3.5),(-6.84,.76,2),(-18.94,14.42,3)]:
        d[:,np.hypot(x-a,y-b)<r]=np.nan
    for line in [4984,5084,5133,6024,6458,6524,6706,6728,6749,6885,6904,7316,7504,9297]:
        d[np.abs(4800+np.arange(3600)*1.25-line)<32]=np.nan
    data[j]=d
    return off,out
def group(ids,stage):
    with ThreadPoolExecutor(3) as p:r=list(p.map(load,ids))
    save(stage+'-offsets.csv',[t for t,_ in r])
    save('discover.csv' if stage=='early' else 'validate.csv',[t for _,jobs in r for t in jobs])
if __name__=='__main__':group(early,'early')
