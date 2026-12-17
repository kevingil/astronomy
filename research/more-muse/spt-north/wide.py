from gather import *
from align import camera,gaussian_filter
import tempfile
def register(j):
    from scipy.ndimage import map_coordinates
    from scipy.stats import median_abs_deviation as mad
    d=np.load(dest/f'{j}-7050.npz')
    m=np.nanmedian(d['flux'][::3],axis=0)
    w0=WCS(fits.Header.fromstring(d['h'].item()))
    im,w,x0,y0=camera('f814w')
    yy,xx=np.indices(m.shape)
    a,b=w0.all_pix2world(xx,yy,0)
    u,v=w.all_world2pix(a,b,0)
    template=map_coordinates(gaussian_filter(im,3.5),[v-y0,u-x0],order=1)
    def normalize(image):
        smooth=gaussian_filter(image,.9)
        z=smooth-gaussian_filter(smooth,5)
        return np.clip(z/mad(z.ravel(),scale='normal'),-4,9)
    t=normalize(template)
    z=normalize(np.nan_to_num(m,nan=np.nanmedian(m)))
    size=22
    inner=np.s_[size:-size,size:-size]
    def score(dx,dy):
        shifted=map_coordinates(t,[yy[inner]+dy,xx[inner]+dx],order=1)
        return np.corrcoef(z[inner].ravel(),shifted.ravel())[0,1]
    from scipy.optimize import minimize
    values=np.array([[score(i,l) for i in range(-size,size+1)] for l in range(-size,size+1)])
    iy,ix=np.unravel_index(np.argmax(values),values.shape)
    opt=minimize(lambda x:-score(*x),[ix-size,iy-size],bounds=[(-size,size)]*2)
    print(j,opt.x,-opt.fun,np.median(values),flush=True)
    return dict(j=j,dx=opt.x[0],dy=opt.x[1],correlation=-opt.fun,median=np.median(values))
if __name__=='__main__':
    import align
    with tempfile.TemporaryDirectory(dir=dest) as temp:
        real=dest
        cubes.folder=Path(temp)
        row=cubes.piece((0,7050))
        assert row['science']==read('discover.csv')[0]['science']
        dest=Path(temp)
        save('wide.csv',[register(0)])
