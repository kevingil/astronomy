"""Check DR11 astrometry against the wider, higher-resolution Webb field."""
from gather import *
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.stats import median_abs_deviation as mad
from scipy.optimize import minimize
m,h=fits.getdata(dest/'ls-dr11.fits',header=True)
w=WCS(h).celestial
y,x=np.mgrid[37:203,37:203]
a,b=w.all_pix2world(x,y,0)
def normalize(m):
    z=m-gaussian_filter(m,6)
    return np.clip(z/mad(z.ravel(),scale='normal'),-4,8)
out=[]
for r in read('webb-images.csv'):
    data=np.load(dest/(r['name']+'.npz'))
    cam=WCS(fits.Header.fromstring(data['h'].item())).celestial
    u,v=cam.all_world2pix(a,b,0)
    scale=3600*np.sqrt(abs(np.linalg.det(cam.pixel_scale_matrix)))
    for blur in [.3,.4,.5]:
        d=gaussian_filter(data['m'],blur/scale)
        z=normalize(map_coordinates(d,[v-data['y'],u-data['x']],order=1))
        for band in [1,2,3]:
            ref=normalize(m[band])
            def loss(p):
                t=map_coordinates(ref,[y+p[1],x+p[0]],order=1)
                return -np.corrcoef(t.ravel(),z.ravel())[0,1]
            opt=minimize(loss,[0.,0.],bounds=[(-2,2)]*2,method='Powell')
            out.append(dict(webb=r['name'],band=h['BAND'+str(band)],sigma=blur,west=opt.x[0]*.2,north=opt.x[1]*.2,correlation=-opt.fun))
save('registration.csv',out)
