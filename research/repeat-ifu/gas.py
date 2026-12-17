"""Fit [O III] channel maps and compare to continuum PSFs and injected point sources."""
from line_search import *
from mirror import fit,fwhm
from native import profile
from astropy.cosmology import Planck18
from scipy.ndimage import shift
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
import astropy.units as u
def mapfit(a,v,l,x,y,cx,cy):
    on=abs(v/l-1)<.00062
    off=(abs(v/l-1)>.002)&(abs(v/l-1)<.005)
    m=np.nanmean(a[on],axis=0)-np.nanmean(a[off],axis=0)
    m[~np.all(np.isfinite(a[on]),axis=0)]=np.nan
    c,dx,dy,h=fit(m,x,y,cx,cy,.365,.14)
    return m,c,dx,dy,h

if __name__=='__main__':
    rows=[]
    tests=[]
    fig,ax=plt.subplots(2,3,figsize=(11,6.7))
    for j,phase in enumerate(['early','late']):
        t=next(r for r in read('native.csv') if r['idx']=='4' and r['phase']==phase)
        p,h,a,w,v=load(4,phase)
        y,x=np.indices(a.shape[1:])
        x=(x-int(t['star_x']))*.1
        y=(y-int(t['star_y']))*.1
        z=6.52111
        l=rest[0]*(1+z)
        cont=np.nanmedian(a[(abs(v/l-1)>.019)&(abs(v/l-1)<.045)],axis=0)
        psf,u0,v0,h0=fit(cont,x,y,0,0,.38,.105)
        x-=u0
        y-=v0
        m,c,dx,dy,h1=mapfit(a,v,l,x,y,1.68,.05)
        print(phase,u0,v0,dx,dy,fwhm(c),fwhm(psf),fwhm(c-psf),flush=True)
        # Inject a point source with same peak at same detector position into offset spectral slabs.
        template=shift(np.nan_to_num(cont)/h0,[10*dy,10*dx],order=3)
        template[np.hypot(x-dx,y-dy)>.55]=0
        for k in range(-120,121):
            if abs(k)<4:continue
            ell=l+k*8*np.median(np.diff(v))
            on=abs(v/ell-1)<.00062
            off=(abs(v/ell-1)>.002)&(abs(v/ell-1)<.005)
            if on.sum()<4 or off.sum()<8:continue
            noise=np.nanmean(a[on],axis=0)-np.nanmean(a[off],axis=0)
            noise[~np.all(np.isfinite(a[on]),axis=0)]=np.nan
            if np.isfinite(noise[np.hypot(x-dx,y-dy)<.3]).mean()<.9:continue
            c0,xx,yy,amp=fit(noise+h1*template,x,y,1.68,.05,.365,.14)
            tests.append(dict(phase=phase,k=k,major=fwhm(c0)[0],minor=fwhm(c0)[1],area=np.sqrt(np.linalg.det(c0)),west=xx,north=yy))
        group=[r for r in tests if r['phase']==phase]
        rows.append(dict(phase=phase,west=dx,north=dy,observed_major=fwhm(c)[0],observed_minor=fwhm(c)[1],
            psf_major=fwhm(psf)[0],psf_minor=fwhm(psf)[1],deconv_major=fwhm(c-psf)[0],deconv_minor=fwhm(c-psf)[1],
            controls=len(group),larger_area=sum(r['area']>=np.sqrt(np.linalg.det(c)) for r in group)))
        for a0,img,x0,title in zip(ax[j],[cont,m,m-h1*template],[0,1.68,1.68],['Quasar continuum','[O III] 5008','After point-source subtraction']):
            a0.pcolormesh(x-x0,y,img/(h0 if x0==0 else h1),shading='auto',cmap='inferno',vmin=-.17,vmax=1.1)
            a0.set(xlim=(-.6,.6),ylim=(-.6,.6),aspect='equal')
            if j==0:a0.set_title(title)
        ax[j,0].set_ylabel(phase+' visit')
    fig.supxlabel('West of panel center (arcsec)')
    fig.supylabel('North of quasar (arcsec)')
    fig.tight_layout()
    fig.savefig('gas.png',dpi=110)
    save('gas.csv',rows)
    save('injections.csv',tests)
    print(Planck18.luminosity_distance(z),Planck18.lookback_time(z),Planck18.kpc_proper_per_arcmin(z)/60)
