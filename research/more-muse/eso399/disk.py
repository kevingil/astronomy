"""Follow-up velocity context in wide-field data."""
from gather import *
import warnings,time
from scipy.ndimage import map_coordinates,gaussian_filter
warnings.filterwarnings('ignore',module='astropy.wcs')
def fetch(j,k,l,r,center):
    t=cubes.blocks[j]
    label=dest/f'context-{j}-{k}.npz'
    off=read('registration.csv')[j]
    u,v=[float(off[key]) for key in ('dx','dy')]
    ra,dec=sky(center[0]-u*.2,center[1]-v*.2)
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{ra} {dec} {r}',BAND=f'{k*1.e-10:.7e} {l*1.e-10:.7e}')
    for n in range(3):
        try:
            r0=requests.get(url,timeout=90)
            r0.raise_for_status()
            with fits.open(io.BytesIO(r0.content)) as hd:
                h=hd[0].header
                raw=' '.join(h[q] for q in h if q.startswith('PROV'))
                assert raw==t['raw']
                d=hd['DATA'].data
                w=WCS(hd['DATA'].header)
                wave=w.spectral.pixel_to_world_values(np.arange(len(d)))*1e10
                y,x=np.indices(d.shape[1:])
                a,b=rel(*w.celestial.all_pix2world(x+u,y+v,0))
                np.savez_compressed(label,x=a,y=b,v=wave,d=d)
                print(j,k,d.shape,flush=True)
                return dict(j=j,k=k,url=url,science=hashlib.sha256(d.tobytes()).hexdigest(),raw=raw)
        except Exception as e:
            print(j,k,n,str(e)[:120],flush=True)
            if n==2:raise
            time.sleep(5)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        save('context.csv',list(pool.map(lambda t:fetch(*t),[(j,6665,6795,.00375,(-1.95,2.08)) for j in [1,6]]+[(j,7935,8065,.0018,(13,-4.5)) for j in [1,6]])))
