"""Select relatively bright, compact empirical PSF candidates from the same mosaic."""
from camera import *
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
def select(t):
    name=t['name']
    d=Table.read(cache/(name+'.ecsv'),format='ascii.ecsv')
    c=d['sky_centroid']
    sep=c.separation(SkyCoord(36.110621,-47.19149,unit='deg')).arcsec
    q=np.argmin(sep)
    mag=d['aper_total_abmag']
    ci=d['CI_70_30']
    use=(sep>7)&(sep<118)&(~d['is_extended'])&(mag>16)&(mag<21)&(abs(ci-ci[q])<.42)
    ix=np.where(use)[0]
    rank=mag[ix]+.01*sep[ix]+abs(ci[ix]-ci[q])
    return [dict(name=name,label=d['label'][j],sep=sep[j],ra=c.ra.deg[j],dec=c.dec.deg[j],mag=mag[j],ci=ci[j],url=t['url']) for j in ix[np.argsort(rank)[:5]]]
def acquire(t):
    name=t['name']
    d=np.load(cache/(name+'.npz'))
    h=fits.Header.fromstring(d['h'].item())
    w=WCS(h).celestial
    label=name+'-'+str(t['label'])
    path=cache/(label+'.npz')
    if path.exists():return json.loads(path.with_suffix('.json').read_text())
    x,y=np.rint(w.all_world2pix(t['ra'],t['dec'],0)).astype(int)
    width=h['NAXIS1']
    radius=round(2.7/(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600))
    base=next(r for r in read('images.csv') if r['name']==name)
    offset=int(base['start'])-int(d['y'])*4*width
    start=offset+4*(y-radius)*width
    n=2*radius*width*4
    r=dict(t,start=int(start),n=n,sha='',error='')
    try:
        assert min(x,y,h['NAXIS2']-y,width-x)>radius
        raw=get(t['url'],start,n)
        m=np.frombuffer(raw,dtype='>f4').reshape(2*radius,width)[:,x-radius:x+radius]
        r['sha']=hashlib.sha256(raw).hexdigest()
        np.savez(path,m=m)
        path.with_suffix('.json').write_text(json.dumps(r,default=lambda a:a.item()))
        print(label,np.isfinite(m).mean(),flush=True)
    except Exception as e:r['error']=repr(e)
    return r
if __name__=='__main__':
    jobs=[t for r in read('images.csv') if r['idx']=='4' for t in select(r)]
    with ThreadPoolExecutor(2) as pool:
        save('stars.csv',list(pool.map(acquire,jobs)))
