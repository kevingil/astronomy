"""Stream science cubes into four RAM-resident grids with auditable input hashes."""
from gather import *
import align,time,warnings
import grid
grid.axis=np.arange(-46,47)*2
warnings.filterwarnings('ignore',module='astropy.wcs')
warnings.filterwarnings('ignore','All-NaN')
data={}
def fetch(j,k):
    t=cubes.blocks[j]
    ra,dec=gs.a,gs.b
    if j==0:
        ra-=22*.2/3600/np.cos(np.deg2rad(dec))
        dec+=34*.2/3600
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
        if k==6900:
            m=np.nanmedian(a[::3],axis=0)
            off=align.register(j,m,w)
            assert off['correlation']>.45 and max(abs(off['dx']),abs(off['dy']))<40
        xy=np.array(w.all_world2pix(gs.a,gs.b,0))-[off['dx'],off['dy']]
        assert min(xy)>92 and max(xy)<135
        expected=np.arange(k,k+300,1.25)
        ix=np.rint((expected-v[0])/1.25).astype(int)
        assert max(abs(expected-v[ix]))<.15 and ix.min()>=18 and ix.max()<len(v)-18
        g=grid.filter_cube(a,xy)[ix]
        row.update(grid=hashlib.sha256(g.tobytes()).hexdigest())
        out.append(row)
        i=round((k-4800)/1.25)
        d[i:i+240]=g
        print(j,k,row['grid'][:9],flush=True)
    d[783:953]=np.nan
    data[j]=d
    return off,out
def group(ids,stage):
    with ThreadPoolExecutor(3) as p:r=list(p.map(load,ids))
    save(stage+'-offsets.csv',[t for t,_ in r])
    save('discover.csv' if stage=='early' else 'validate.csv',[t for _,jobs in r for t in jobs])
if __name__=='__main__':group(early,'early')
