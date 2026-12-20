"""Use the Legacy Surveys DR11 i-band image to register MUSE blocks."""
from gather import *
def camera(band):
    r=next(r for r in read('imaging.csv') if r['key']=='ls-dr11.fits')
    path=dest/r['key']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha']
    h=fits.getheader(path)
    assert h['VERSION']=='DR11' and h['BAND2']=='i'
    return fits.getdata(path)[2],WCS(h).celestial,0,0
def register(j,m,w0,size=12,band='i'):
    from scipy.ndimage import gaussian_filter
    from scipy.ndimage import map_coordinates
    from scipy.stats import median_abs_deviation as mad
    im,w,x0,y0=camera(band)
    yy,xx=np.indices(m.shape)
    a,b=w0.all_pix2world(xx,yy,0)
    u,v=w.all_world2pix(a,b,0)
    template=map_coordinates(gaussian_filter(np.nan_to_num(im),.7),[v-y0,u-x0],order=1)
    def normalize(image):
        smooth=gaussian_filter(image,.9)
        z=smooth-gaussian_filter(smooth,5)
        return np.clip(z/mad(z.ravel(),scale='normal'),-4,9)
    t=normalize(template)
    z=normalize(np.nan_to_num(m,nan=np.nanmedian(m)))

    inner=np.s_[47:-47,47:-47] if j==0 else np.s_[size:-size,size:-size]
    guide=read("geometry.csv")[j]
    ox,oy=int(guide["dx"]),int(guide["dy"])
    def score(dx,dy):
        shifted=map_coordinates(t,[yy[inner]+dy,xx[inner]+dx],order=1)
        return np.corrcoef(z[inner].ravel(),shifted.ravel())[0,1]
    from scipy.optimize import minimize
    values=np.array([[score(i+ox,l+oy) for i in range(-size,size+1)] for l in range(-size,size+1)])
    iy,ix=np.unravel_index(np.argmax(values),values.shape)
    opt=minimize(lambda x:-score(*x),[ix-size+ox,iy-size+oy],bounds=[(v-size,v+size) for v in (ox,oy)])
    print(j,opt.x,-opt.fun,np.median(values),flush=True)
    return dict(j=j,dx=opt.x[0],dy=opt.x[1],correlation=-opt.fun,median=np.median(values))
