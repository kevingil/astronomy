"""Exploratory local morphology diagnostic on native sky pixels."""
from direct import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from astropy.cosmology import Planck18
import warnings
warnings.filterwarnings('ignore',module='astropy.wcs')
def mirror(m,x,y):
    yy,xx=np.indices(m.shape)
    mat=np.stack([x.ravel(),y.ravel(),np.ones(x.size)]).T
    cy,cx=np.linalg.lstsq(mat,np.c_[yy.ravel(),xx.ravel()],rcond=None)[0][-1]
    return m-map_coordinates(m,[2*cy-yy,2*cx-xx],order=3,cval=np.nan)
def fit(m,x,y,cx,cy,radius,limit):
    r=np.hypot(x-cx,y-cy)
    good=(r<radius)&np.isfinite(m)
    a=x[good]-cx
    b=y[good]-cy
    u=m[good]
    level=np.median(u)
    def res(p):
        h,dx,dy,w,t,k,bg,gx,gy=p
        j,l=(a-dx)/w,(b-dy)/t
        return h*np.exp(-.5*(j*j+l*l-2*k*j*l)/(1-k*k))+bg+gx*a+gy*b-u
    p=least_squares(res,[u.max()-level,0,0,.055,.055,0,level,0,0],
        bounds=([0,-limit,-limit,.01,.01,-.87,-np.inf,-np.inf,-np.inf],[np.inf,limit,limit,.22,.22,.87,np.inf,np.inf,np.inf]),max_nfev=300).x
    h,dx,dy,w,t,k=p[:6]
    cov=np.array([[w*w,k*w*t],[k*w*t,t*t]])
    return cov,cx+dx,cy+dy,h
def fwhm(c):return np.round(2.355*np.sqrt(np.clip(np.linalg.eigvalsh(c)[::-1],0,None)),4)
def photom(m,x,y,u,v):
    r=np.hypot(x-u,y-v)
    return np.mean(m[r<=.125])-np.median(m[(r>.185)&(r<=.31)])
if __name__=='__main__':
    fig,axes=plt.subplots(1,3,figsize=(10.5,3.6))
    rows=[]
    controls=[]
    for ax,band in zip(axes,['f115w','f200w','f356w']):
        name='jw02078-o003_t004_nircam_clear-'+band
        m,x,y,s,a,b=loadband(name)
        psf=fit(m,x,y,0,0,.21,.055)[0]
        z=mirror(m,x,y)
        data=gaussian_filter(np.nan_to_num(z),.025/s)
        sky=(np.hypot(x,y)>1.5)&(np.hypot(x,y)<2)
        ax.pcolormesh(x,y,np.arcsinh(data/mad(data[sky],scale='normal')),shading='auto',cmap='RdBu_r',vmin=-2.7,vmax=2.7)
        ax.set(xlim=(.9,2.45),ylim=(-.775,.775),aspect='equal',title=band.upper())
        ax.add_patch(plt.Circle((1.68,.05),.16,fill=False,color='#ffab00',lw=1.3))
        for kind,im in [('direct',m),('rotated subtraction',z)]:
            cov,u,v,h=fit(im,x,y,1.68,.05,.23,.105)
            value=photom(im,x,y,1.68,.05)
            positions=np.arange(36)*np.pi/18
            comp=np.array([photom(im,x,y,1.68*np.cos(t)-.05*np.sin(t),.05*np.cos(t)+1.68*np.sin(t)) for t in positions])
            for j,t in enumerate(comp):controls.append(dict(filter=band,mode=kind,angle=10*j,mean_minus_annulus=t))
            stat=(value-np.median(comp[1:]))/mad(comp[1:],scale='normal')
            rows.append(dict(filter=band,mode=kind,west=round(u,4),north=round(v,4),
                ra=round(a-u/(3600*np.cos(np.deg2rad(b))),8),dec=round(b+v/3600,8),
                major=fwhm(cov)[0],minor=fwhm(cov)[1],psf_major=fwhm(psf)[0],psf_minor=fwhm(psf)[1],
                deconv_major=fwhm(cov-psf)[0],deconv_minor=fwhm(cov-psf)[1],
                contrast=round(stat,2),controls_ge=int(sum(comp[1:]>=value))))
    fig.supxlabel('West of quasar (arcsec)')
    fig.supylabel('North of quasar (arcsec)')
    fig.tight_layout()
    fig.savefig('mirror.png',dpi=125)
    save('shape.csv',rows)
    save('controls.csv',controls)
