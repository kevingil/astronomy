"""Retain small, spatially resampled central spectra. Use native wavelength axes."""
from gather import *
from scipy.ndimage import gaussian_filter,map_coordinates
import warnings,time
warnings.filterwarnings('ignore',module='astropy.wcs')
offsets=read('registration.csv')
Y,X=np.mgrid[-58:59,-58:59]*.05
cx,cy=-1.95,2.08
Z=.0251503
bands=[(6660,6940),(4938,5175),(6420,6552)]
def fetch(j,k,l):
    path=dest/f'central-{j}-{k}.npz'
    if path.exists():
        r=read(path.with_suffix('.csv'))[0]
        assert r['hash']==hashlib.sha256(path.read_bytes()).hexdigest()
        return r
    off=offsets[j]
    ra,dec=sky(cx-float(off['dx'])*.02542,cy-float(off['dy'])*.02542)
    t=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{ra} {dec} 0.00089',BAND=f'{k*1e-10:.7e} {l*1e-10:.7e}')
    for n in range(4):
        try:
            r=requests.get(url,timeout=150)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                h=hd[0].header
                raw=' '.join(h[q] for q in h if q.startswith('PROV'))
                assert raw==t['raw']
                w=WCS(hd['DATA'].header)
                a=hd['DATA'].data
                assert w.wcs.ctype[2]=='AWAV'
                v=w.spectral.pixel_to_world_values(np.arange(len(a)))*1e10
                u,q=w.celestial.all_world2pix(*sky(X+cx,Y+cy),0)
                u-=float(off['dx'])
                q-=float(off['dy'])
                assert min(u.min(),q.min(),a.shape[2]-u.max(),a.shape[1]-q.max())>4
                arr=np.array([map_coordinates(gaussian_filter(m.astype('f'),1.15),[q,u],order=1) for m in a])
                np.savez_compressed(path,v=v,a=arr)
                row=dict(j=j,block=t['obs_id'],date=h['DATE-OBS'],raw=raw,start=k,url=url,science=hashlib.sha256(a.tobytes()).hexdigest(),hash=hashlib.sha256(path.read_bytes()).hexdigest(),coverage=np.isfinite(arr).mean())
                save(path.with_suffix('.csv'),[row])
                print(j,k,a.shape,row['coverage'],flush=True)
                return row
        except Exception as e:
            print(j,k,n,str(e)[:140],flush=True)
            if n==3:raise
            time.sleep(5)
def get(ids,stage):
    with ThreadPoolExecutor(2) as p:
        rows=list(p.map(lambda t:fetch(*t),[(j,k,l) for k,l in bands for j in ids]))
    save('central-'+stage+'.csv',rows)
if __name__=='__main__':get([0,2,3],'early')
