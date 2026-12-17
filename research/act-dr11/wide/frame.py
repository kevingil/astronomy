from pathlib import Path
import sys,io,urllib.parse
sys.path.insert(0,'../../spt-ne')
from retrieve import *
from scipy.ndimage import gaussian_filter,maximum_filter,map_coordinates,distance_transform_edt
from scipy.stats import median_abs_deviation as mad
from scipy.spatial import cKDTree
import warnings
warnings.filterwarnings('ignore',message='.*unitfix.*')
ra,dec=63.547849,-46.208236
def url(base,**kw):return base+'?'+urllib.parse.urlencode(kw)
def getvis():
    path=next(t['url'] for t in read('../tiles.csv') if t['band']=='ACT-VIS')
    r=requests.get(url('https://eas.esac.esa.int/sas-cutout/cutout',TAPCLIENT='ASTROQUERY',FILEPATH='/data/euclid/repository_dr1/DR1/R1/'+path.split('/dr1/')[-1],POS=f'CIRCLE,{ra},{dec},0.012'),timeout=70)
    r.raise_for_status()
    im,h=fits.getdata(io.BytesIO(r.content),header=True)
    return im,WCS(h).celestial,dict(url=r.url,sha=hashlib.sha256(r.content).hexdigest(),width=im.shape[1],height=im.shape[0])
def get(j,l,width=23):
    t=next(t for t in read('../../ab/muse/act-inputs.csv') if int(t['j'])==j)
    path=t['url'].split('&CIRCLE')[0]+f'&CIRCLE={ra}+{dec}+0.0105&BAND={(l-width)*1e-10:.9e}+{(l+width)*1e-10:.9e}'
    r=requests.get(path,timeout=120)
    r.raise_for_status()
    with fits.open(io.BytesIO(r.content)) as h:
        raw=' '.join(h[0].header[k] for k in h[0].header if k.startswith('PROV'))
        assert raw==t['raw']
        f=h['DATA'].data.astype('f')
        w=WCS(h['DATA'].header)
        u,v=w.celestial.all_world2pix(ra,dec,0)
        assert np.allclose(w.celestial.pixel_scale_matrix*3600,np.diag([-.2,.2]),atol=.00001)
        assert w.wcs.ctype[2]=='AWAV'
        wave=w.spectral.pixel_to_world_values(np.arange(len(f)))*1e10
        return wave,f,w.celestial,dict(j=j,obs=t['obs'],raw=raw,url=r.url,sha=hashlib.sha256(r.content).hexdigest(),x=u,y=v,width=f.shape[2],height=f.shape[1],lam=l)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(getvis)
        b=pool.submit(get,0,6900)
        for job in (a,b):
            try:print(job.result()[-1],flush=True)
            except Exception as e:print(str(e)[:300])
