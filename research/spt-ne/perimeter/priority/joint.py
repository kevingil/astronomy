"""Fit both light peaks after convolution with four local Euclid PSF stamps."""
from localpsf import *
from astropy.wcs import WCS
from scipy.optimize import least_squares
from scipy.ndimage import fourier_shift
from scipy.stats import median_abs_deviation as mad
bg=(62.80337538,-48.31696603)
def image():
    d,h=fits.getdata(cache/'VIS.fits',header=True)
    w=WCS(h)
    p,q=np.array(w.all_world2pix([[ra,dec],bg],0))
    x,y=np.rint((p+q)/2).astype(int)
    return d[y-22:y+23,x-22:x+23].astype(float)*10**((31.4-h['MAGZERO'])/2.5),p-[x,y],q-[x,y]
def model(ref,r,kind,order,return_images=False):
    d,p,q=image()
    psf=np.load(cache/f"242-psf-{ref['index']}.npy")
    assert hashlib.sha256(psf.tobytes()).hexdigest()==ref['stamp']
    fft=np.fft.fft2(np.pad(psf,12)/psf.sum())
    v,u=np.mgrid[-22:23,-22:23]
    take=u*u+v*v<=r*r
    modes=np.array([u**0,u/r,v/r,(u/r)**2,u*v/r**2,(v/r)**2],float)[:3*order]
    freq=2*np.pi*np.fft.fftfreq(45)
    k,l=np.meshgrid(freq,freq)
    def component(center,abc,profile='gauss'):
        t=np.exp(-1j*(k*center[0]+l*center[1]))
        if profile=='pair':
            dx,dy,ratio=abc
            a=k*dx+l*dy
            t*=(1-ratio)*np.exp(-1j*ratio*a)+ratio*np.exp(1j*(1-ratio)*a)
        elif profile!='point':
            s,h,rho=abc
            a=(s*k)**2+(h*l)**2+2*s*h*k*l*rho
            t*=np.exp(-.5*a) if profile=='gauss' else (1+a)**(-1.5)
        return np.fft.ifft2(fft*t).real
    def generate(z,ret=False):
        arr=[component(q+z[:2],z[2:5]),component(q+z[:2],z[5:8])]
        if kind!='single':arr.append(component(p+z[8:10],z[10:],kind))
        A=np.stack([*arr,*modes])
        B=A[:,take]
        coeff=np.linalg.lstsq(B.T,d[take],rcond=None)[0]
        if ret:return A,coeff
        return coeff@B-d[take]
    init=[0.,0.,.9,.8,.1,4.,4.,.2]
    low=[-.95,-.95,.03,.03,-.9,2.,2.,-.88]
    high=[.95,.95,2.6,2.6,.9,10.,10.,.88]
    if kind!='single':
        init.extend([0,0])
        low.extend([-1.5,-1.5])
        high.extend([1.5,1.5])
    seeds=[[]]
    if kind in ['gauss','exp']:
        seeds=[[.8,.65,0.]]
        low.extend([.02,.02,-.95])
        high.extend([4.,4.,.95])
    if kind=='pair':
        seeds=[[1.4,.5,.3],[-1.4,.5,.3],[.2,-1.5,.3],[-.3,1.5,.3]]
        low.extend([-3.5,-3.5,.05])
        high.extend([3.5,3.5,.5])
    fit=min([least_squares(generate,init+s,bounds=(low,high),max_nfev=160,ftol=1e-8) for s in seeds],key=lambda t:t.cost)
    z=fit.x
    A,C=generate(z,True)
    result=dict(psf=ref['index'],radius=r,order=order,kind=kind,n=take.sum(),sse=fit.fun@fit.fun,active=sum(abs(fit.active_mask)),ok=fit.success,
                bg1=C[0],bg2=C[1],bgdx=z[0]*.1,bgdy=z[1]*.1,fg='',fgdx='',fgdy='',major_re='',minor_re='',pa='',pair_sep='')
    if kind!='single':result.update(fg=C[2],fgdx=z[8]*.1,fgdy=z[9]*.1)
    if kind=='pair':result['pair_sep']=np.hypot(*z[10:12])*.1
    if kind in ['gauss','exp']:
        s,h,rho=z[10:]
        vals,vec=np.linalg.eigh([[s*s,s*h*rho],[s*h*rho,h*h]])
        a,b=np.sqrt(vals[::-1])*(.117741 if kind=='gauss' else .167835)
        result.update(major_re=a,minor_re=b,pa=np.degrees(np.arctan2(-vec[0,1],vec[1,1]))%180)
    if return_images:return d,np.einsum('i,ijk->jk',C,A),A[:3]*C[:3,None,None]
    return result
def batch(ref):
    rows=[]
    for r in [14,19]:
        for order in [1,2]:
            for kind in ['single','point','gauss','exp','pair']:
                rows.append(model(ref,r,kind,order))
    print(ref['index'],flush=True)
    return rows
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as pool:save('joint.csv',[t for group in pool.map(batch,read('localpsf.csv')) for t in group])
