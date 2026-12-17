"""Test whether continuum follows the oxygen peak after removing bright lines."""
from fit import *
from morph import pos,fit_stamp,widths,stars,fits,WCS
from scipy.ndimage import shift,gaussian_filter
from scipy.stats import median_abs_deviation
from scipy.optimize import least_squares

def model_map(a,x,y,dx,dy,rad,psf):
    r=np.hypot(x-dx,y-dy)
    sel=(r<rad)&np.isfinite(a)
    u=x[sel]-dx
    w=y[sel]-dy
    X=np.stack([np.ones_like(u),u,w,u**2,w**2,u*w],axis=1)
    templ=np.exp(-.5*(u*u+w*w)/psf**2)
    m=np.column_stack([X,templ])
    p=np.linalg.lstsq(m,a[sel],rcond=None)[0]
    diff=a[sel]-m@p
    return p[-1], np.sqrt(np.mean(diff**2)),len(u)

def linefree(j):
    v,a,x,y=arrays(84,j)
    ok=((v>5050)&(v<5770))|((v>6000)&(v<7500))|((v>7700)&(v<8650))
    for z in [.32047,.41259,.424]:
        for l in [3727,3869,3968,4102,4340,4363,4861,4959,5007,5876,6300,6548,6563,6583,6716,6731]:
            ok &= abs(v-l*(1+z))>18
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        a=a[ok]
        noise=np.nanmedian(abs(a),axis=(1,2))
        a=a[noise<np.median(noise)*1.8]
        im=np.nanmedian(a,axis=0)
    return im,x,y

def empirical():
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    r=8
    y,x=np.mgrid[-r:r+1,-r:r+1]
    ok=np.hypot(x,y)<=r
    p,g,b,sse,a=fit_stamp(m,333,665,r,2)
    X=np.array([np.ones_like(x),x,y,x*x,x*y,y*y]).reshape(6,-1).T
    for j,i in stars:
        _,_,bg,_,stamp=fit_stamp(m,i,j,r,2)
        def residual(q,blur):
            template=shift(stamp-bg,(q[0],q[1]),order=3,mode='nearest')
            if blur:
                template=gaussian_filter(template,q[2])
            design=np.column_stack([X,template.ravel()])[ok.ravel()]
            coef=np.linalg.lstsq(design,a[ok],rcond=None)[0]
            return design@coef-a[ok]
        t=least_squares(residual,[0,0],args=(False,),bounds=(-1.5,1.5))
        s=least_squares(residual,[0,0,1],args=(True,),bounds=([-1.5,-1.5,0],[1.5,1.5,3]))
        yield dict(x=j,y=i,point_sse=t.cost*2,broadened_sse=s.cost*2,
                   extra_fwhm=s.x[2]*.235482)

if __name__=='__main__':
    save(base/'psf.csv',list(empirical()))
    rows=[]
    for j in range(4):
        im,x,y=linefree(j)
        for r in [1.,1.2,1.4]:
            amp,rms,n=model_map(im,x,y,.21,-.18,r,.34)
            rows.append(dict(j=j,radius=r,amp=amp,rms=rms,n=n))
    save(base/'continuum.csv',rows)
