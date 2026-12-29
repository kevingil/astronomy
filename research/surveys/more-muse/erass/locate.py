"""Check the MUSE narrow-field footprint and known image positions before a search."""
from gather import *
from scipy.ndimage import gaussian_filter,maximum_filter
import warnings,time
warnings.filterwarnings('ignore',module='astropy.wcs')
warnings.filterwarnings('ignore','All-NaN')
targets={'A':(75.372574,-7.551979),'B':(75.373176,-7.551526),'galaxy':(75.3727,-7.5516),'star':(75.373665,-7.551639)}
def fetch(j):
    t=cubes.blocks[j]
    url=make('https://dataportal.eso.org/dataPortal/soda/sync',ID=t['access_url'].split('ID=')[-1],CIRCLE=f'{gs.a} {gs.b} 0.00105',BAND='7.1e-7 7.16e-7')
    for n in range(3):
        try:
            r=requests.get(url,timeout=90)
            r.raise_for_status()
            with fits.open(io.BytesIO(r.content)) as hd:
                hdr=hd[0].header
                assert ' '.join(hdr[k] for k in hdr if k.startswith('PROV'))==t['raw']
                w=WCS(hd['DATA'].header).celestial
                d=hd['DATA'].data
                m=np.nanmedian(d,axis=0)
                np.savez_compressed(dest/f'ref-{j}.npz',m=m,h=w.to_header().tostring())
                row=dict(j=j,block=t['obs_id'],url=url,science=hashlib.sha256(d.tobytes()).hexdigest(),valid=np.isfinite(m).mean(),nx=m.shape[1],ny=m.shape[0])
                return row
        except Exception as e:
            print(str(e)[:120],flush=True)
            if n==2:raise
            time.sleep(4)
def centers(j):
    d=np.load(dest/f'ref-{j}.npz')
    m=d['m']
    w=WCS(fits.Header.fromstring(d['h'].item()))
    z=gaussian_filter(np.nan_to_num(m),1.6)
    peaks=np.argwhere(z==maximum_filter(z,17))
    sky=sorted(peaks,key=lambda p:-z[tuple(p)])[:8]
    out=[]
    for i,(y,x) in enumerate(sky):
        a,b=w.all_pix2world(x,y,0)
        out.append(dict(j=j,rank=i,x=x,y=y,ra=float(a),dec=float(b),height=z[y,x],west=(targets['A'][0]-a)*3600*np.cos(np.deg2rad(gs.b)),north=(b-targets['A'][1])*3600))
    return out
if __name__=='__main__':
    with ThreadPoolExecutor(2) as p:save('preview.csv',list(p.map(fetch,range(6))))
    save('peaks.csv',[t for j in range(6) for t in centers(j)])
