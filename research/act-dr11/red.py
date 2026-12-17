"""Test ACT 192 Balmer predictions with the original pixel offsets, including >9300 Å."""
import sys
sys.path.insert(0,'../spt-ne')
from retrieve import *
from scipy.stats import median_abs_deviation as mad
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from astropy.io.fits.verify import VerifyWarning
import warnings
warnings.filterwarnings('ignore',message='.*unitfix.*')

def fetch(t):
    j=int(t['j'])
    url=t['url'].split('&BAND')[0]+'&BAND=7.89e-7+9.349e-7'
    # Translate from the original 206 by 206 science grid to a smaller cutout.
    url=url.split('&CIRCLE')[0]+'&CIRCLE=63.55324+-46.20739+0.0016&BAND=7.89e-7+9.349e-7'
    dst=cache/f'act192-{j}.fits'
    if not dst.exists():
        r=requests.get(url,timeout=100)
        r.raise_for_status()
        assert r.content.startswith(b'SIMPLE')
        dst.write_bytes(r.content)
    original=t['url'].split('&BAND')[0]+'&BAND=7.99e-7+8.00e-7'
    astrometry=cache/f'act192-ref-{j}.fits'
    if not astrometry.exists():
        r=requests.get(original,timeout=55)
        r.raise_for_status()
        assert r.content.startswith(b'SIMPLE')
        astrometry.write_bytes(r.content)
    w0=WCS(fits.getheader(astrometry,'DATA')).celestial
    cx,cy=w0.all_world2pix(63.547849,-46.208236,0)
    with fits.open(dst) as hd:
        h=hd[0].header
        assert ' '.join(h[k] for k in h if k.startswith('PROV'))==t['raw']
        w=WCS(hd['DATA'].header)
        assert w.wcs.ctype[2]=='AWAV'
        off=read('../ab/muse/act-offsets.csv')[j]
        # The offset of the sky center from the lower-left edge of the original
        # SODA square can be derived from the original central offset modulo 1.
        a=hd['DATA'].data
        v=w.spectral.pixel_to_world_values(np.arange(len(a)))*1e10
        xx,yy=w.celestial.all_world2pix(63.547849,-46.208236,0)
        u=36+float(off['x'])+round(float(xx-cx))
        b=116+float(off['y'])+round(float(yy-cy))
        y,x=np.indices(a.shape[1:])
        rad=np.hypot(x-u,y-b)
        print(j,a.shape,u,b,v[-1],flush=True)
        flux=np.nansum(a[:,rad<3.1],axis=1)-np.nanmedian(a[:,(rad>6)&(rad<10)],axis=1)*np.sum(rad<3.1)
        row=dict(j=j,url=url,reference=original,obs=t['obs'],raw=t['raw'],x=u,y=b,sha=hashlib.sha256(a.tobytes()).hexdigest())
        return row,v,flux

if __name__=='__main__':
    obs=[t for t in read('../ab/muse/act-inputs.csv') if t['start']=='7800' and t['j']!='2']
    # Omit product 2. Its relative 41-pixel displacement exceeds the new subcube.
    with ThreadPoolExecutor(2) as pool:
        data=list(pool.map(fetch,obs))
    save('red-inputs.csv',[r[0] for r in data])
    rows=[]
    for l in [3726.032,3728.815,3868.76,4101.74,4340.472]:
        w=l*2.146428
        for name,group in [('early',data[:1]),('late',data[1:]),('all',data)]:
            v,f=group[0][1:]
            f=np.mean([t[2] for t in group],axis=0)
            assert all(np.allclose(t[1],v,atol=.3) for t in group)
            s=gaussian_filter1d(f,1.2)
            ref=(abs(v-w)>12)&(abs(v-w)<50)
            sig=mad(s[ref],scale='normal')
            val=(np.interp(w,v,s)-np.median(s[ref]))/sig
            rows.append(dict(rest=l,predicted=w,phase=name,local_score=round(val,3),n=int(ref.sum())))
    save('red-test.csv',rows)
