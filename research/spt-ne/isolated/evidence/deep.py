from archive import *
from scipy.ndimage import maximum_filter,gaussian_filter,map_coordinates
from scipy.spatial import cKDTree
from scipy.stats import median_abs_deviation as mad
from scipy.optimize import least_squares
from companions import vacuum,locations,specweights,sets
def predict(l):
    v=vacuum(l)*vacuum(7059.368)/vacuum(5006.84)
    a=v
    for _ in range(3):a-=vacuum(a)-v
    return a
targets={k:np.array([predict(l) for l in v]) for k,v in sets.items()}
def get(k):
    item=read('cube.csv')[-1]
    lam=targets[k].mean()
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=item['obs_publisher_did'],CIRCLE=f'{ra} {dec} 0.0061',BAND=f'{(lam-27)*1e-10:.9e} {(lam+27)*1e-10:.9e}')
    r=requests.get(url,timeout=130)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as h:
        keys=[i.name for i in h]
        f=h['DATA'].data.astype('f')
        v=h['STAT'].data.astype('f') if 'STAT' in keys else None
        w=WCS(h['DATA'].header)
        x,y=w.celestial.all_world2pix(ra,dec,0)
        wave=w.spectral.pixel_to_world_values(np.arange(len(f)))*1e10
        assert w.wcs.ctype[2]=='AWAV' and np.allclose(w.celestial.pixel_scale_matrix*3600,np.diag([-.2,.2]),atol=.0001)
        hdr=h[0].header
        m=dict(line=k,url=url,sha=hashlib.sha256(r.content).hexdigest(),x=float(x),y=float(y),wave=lam,width=f.shape[-1],height=f.shape[-2],n=len(f),extensions=' '.join(keys),prov=' '.join(str(hdr[p]) for p in hdr if p.startswith('PROV')),unit=h['DATA'].header.get('BUNIT',''))
        print(k,keys,m['width'],m['n'],float(x),float(y),np.isfinite(f).mean(),m['prov'][:110],flush=True)
        return m,wave,f,v,w.celestial
if __name__=='__main__':
    m,wave,f,v,w=get('O3')
    save('pilot.csv',[m])
