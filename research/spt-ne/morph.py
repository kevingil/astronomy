"""Estimate apparent optical widths relative to point sources on the same tile."""
from retrieve import *
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter,maximum_filter
from astropy.io.votable import parse_single_table
from scipy.stats import median_abs_deviation as mad
from astropy.cosmology import Planck18
from astropy.coordinates import SkyCoord
from astropy import units as u

pos=(62.80415,-48.31713)
stars=[(275,63),(45,199),(480,245)]
def widths(p):
    s,t,rho=p[3:6]
    w=np.linalg.eigvalsh([[s*s,rho*s*t],[rho*s*t,t*t]])
    return .235482*np.sqrt(w[::-1])

def fit_stamp(m,i,j,r=7,degree=2,fixed=None):
    y,x=np.mgrid[-r:r+1,-r:r+1]
    a=m[i+y,j+x].astype(float)
    mask=np.hypot(x,y)<=r
    B=np.array([np.ones_like(x),x,y,x*x,x*y,y*y],float)[:3*degree]
    def model(p):
        dx,dy,amp=p[:3]
        s,t,rho=p[3:6] if fixed is None else fixed
        v,w=(x-dx)/s,(y-dy)/t
        g=amp*np.exp(-.5*(v*v+w*w-2*rho*v*w)/(1-rho**2))
        return g,np.einsum('i,ijk->jk',p[-len(B):],B)
    def loss(p):
        g,b=model(p)
        return (a-g-b)[mask]
    initial=np.array([0.,0.,a[r,r]-np.median(a)]+([1.2,1.2,0.] if fixed is None else [])+[np.median(a)]+[0.]*(len(B)-1))
    bound=np.array([2.,2.,np.inf]+([4,4,.85] if fixed is None else [])+[np.inf]*len(B))
    low=-bound
    if fixed is None:
        low[3:5]=.5
    p=least_squares(loss,initial,bounds=(low,bound),ftol=1e-10).x
    g,b=model(p)
    return p,g,b,np.sum(loss(p)**2),a

def flux_lines(z):
    band=parse_single_table(cache/'prior-svo').to_table()
    w,t=map(lambda col:np.array(band[col],float),band.colnames[:2])
    f=0
    rows=read(base/'line-fits.csv')
    for name in ['Hb','weak','OIII','Ha','OII']:
        sel=[r for r in rows if r['id']=='84' and r['line']==name]
        l=np.median([float(r['air']) for r in sel])
        f+=np.median([float(r['flux']) for r in sel])*1e-20*l*np.interp(l,w,t,left=0,right=0)
    return f/np.trapezoid(t/w,w)/2.99792458e18*1e32

def measure():
    z=.41259
    print('line nJy',flux_lines(z))
    print('Planck18',Planck18.luminosity_distance(z),Planck18.comoving_distance(z),Planck18.angular_diameter_distance(z),Planck18.lookback_time(z),Planck18.kpc_proper_per_arcmin(z)/60)
    rows=[]
    for key in ['VIS','Q1','Y','J','H']:
        m,h=fits.getdata(cache/(key+'.fits'),header=True)
        w=WCS(h)
        px,py=w.all_world2pix(*pos,0)
        i,j=round(float(py)),round(float(px))
        for rad in [6,8,10]:
            for degree in [1,2]:
                psfs=[]
                for l,k in stars:
                    p=fit_stamp(m,k,l,rad,degree)[0]
                    psfs.append(p)
                sigma=np.median([p[3:5] for p in psfs])
                p,g,b,sse,a=fit_stamp(m,i,j,rad,degree)
                q,g0,b0,sse0,_=fit_stamp(m,i,j,rad,degree,[sigma,sigma,0])
                ama,ami=widths(p)
                ra,dec=w.all_pix2world(j+p[0],i+p[1],0)
                nJy=g.sum()*10**((31.4-h['MAGZERO'])/2.5)
                rows.append(dict(band=key,radius=rad,degree=degree,ra=float(ra),dec=float(dec),
                        fwhm_major=round(ama,4),fwhm_minor=round(ami,4),psf=round(.235482*sigma,4),
                        star_major=' '.join('%.3f'%widths(p)[0] for p in psfs),
                        flux_nJy=round(nJy,2),residual_ratio=round(sse0/sse,3),
                        peak=round(p[2],6),rms=round(mad((a-b-g).ravel(),scale='normal'),6)))
    save(base/'widths.csv',rows)
if __name__=='__main__':
    measure()
