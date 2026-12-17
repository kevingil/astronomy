"""Construct matched-filter spectra on a common 0.4 arcsec grid."""
from retrieve import cache, bands, read, base, np, WCS, fits, sys, hashlib
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
import time

center = (62.814926, -48.315190)
axis = np.arange(-140, 141, 2)
y,x = np.meshgrid(axis, axis, indexing='ij')
offsets = read(base/'../ab/muse/ne-offsets.csv')

def load(j,b):
    dst = cache/f'{j}-{b}.npz'
    d = np.load(dst)
    a = d['flux']
    assert hashlib.sha256(a.tobytes()).hexdigest()==read(dst.with_suffix('.csv'))[0]['science']
    w = WCS(fits.Header.fromstring(d['h'].item()))
    assert np.allclose(w.pixel_scale_matrix*3600,np.diag([-.2,.2]))
    xy = np.array(w.all_world2pix(*center,0)) - [float(offsets[j][k]) for k in ['dx','dy']]
    return d['wave'],a.astype('f'),xy

def resample(a,xy):
    for dim,coord in [(2,xy[0]),(1,xy[1])]:
        a = gaussian_filter1d(a,1.7,axis=dim,truncate=3)
        i = int(coord)+axis
        f = np.float32(coord%1)
        a = (1-f)*a.take(i,axis=dim)+f*a.take(i+1,axis=dim)
    return a

def filter_cube(a,xy):
    a = resample(a,xy)
    sm = uniform_filter1d(np.nan_to_num(a),9,axis=0)
    a = gaussian_filter1d(a,1.15,axis=0,truncate=3) - .5*(np.roll(sm,14,axis=0)+np.roll(sm,-14,axis=0))
    a -= np.nanmedian(a,axis=(1,2))[:,None,None]
    s = np.nanmedian(abs(a),axis=(1,2))*1.4826
    scale = np.nanmedian(s)
    s[(s < .15*scale)|(s>5*scale)] = np.nan
    return a / s[:,None,None]

def process(j,b):
    out = cache/f'grid-{j}-{b}.npy'
    if out.exists():
        return
    v,a,xy = load(j,b)
    # Stable 1.25 A grid with nearest-channel assignment
    keep = np.arange(b,b+225,1.25)
    ix = np.round((keep-v[0])/1.25).astype(int)
    assert np.max(abs(v[ix]-keep)) < .15 and ix.min()>=18 and ix.max() < len(v)-18
    z = filter_cube(a,xy)[ix]
    z[(keep>=5778)&(keep<=5990)] = np.nan
    np.save(out,z)
    print(j,b,xy,np.isfinite(z).mean(),flush=True)

if __name__ == '__main__':
    group = {'discover':[0,1],'validate':[2,3]}[sys.argv[1]]
    jobs = [(j,b) for b in bands for j in group]
    deadline=time.time()+1400
    while jobs and time.time()<deadline:
        for j,b in jobs.copy():
            if (cache/f'{j}-{b}.csv').exists():
                process(j,b)
                jobs.remove((j,b))
        if jobs:
            time.sleep(5)
    assert not jobs,jobs
