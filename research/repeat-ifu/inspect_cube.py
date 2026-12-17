from download import *
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
def load(i,phase):
    name=read('selected.csv')[i][phase]+'_s3d.fits'
    d=np.load(cache/(name+'.npz'))
    rec=json.loads((cache/(name+'.json')).read_text())
    p,h=[fits.Header.fromstring(d[k].item()) for k in ['p','h']]
    data=d['data']
    assert hashlib.sha256(data.tobytes()).hexdigest()==rec['sci_sha']
    w=WCS(h)
    v=w.spectral.pixel_to_world_values(np.arange(len(data)))*1e10
    return p,h,data.astype('f'),w.celestial,v
if __name__=='__main__':
    for i,t in enumerate(read('selected.csv')):
        try:p,h,a,w,v=load(i,'early')
        except FileNotFoundError:continue
        print(i,t['target'],p.get('ASN_TAB'),p.get('DATE-BEG'),a.shape,h['BUNIT'],v[0],v[-1],np.diff(v).mean(),np.isfinite(a).mean(),np.round(w.pixel_scale_matrix.ravel()*3600,3))
