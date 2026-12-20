"""Spectra of the trial and comparison galaxy, with separate position and redshift fits."""
from field2 import *
from scipy.optimize import least_squares
from astropy.cosmology import Planck18
keys=[(7488,5006.84),(7417,4958.91),(7270,4861.33),(5575,3727.42),(6492,4340.47),(6135,4101.74),(6670,4459.75),(9065,3727.42)]
def load(j,k):
    f=np.load(dest/f'line-{j}-{k}.npz')
    d=f['cube']
    t=next(r for r in read('maps.csv')+read('ancillary.csv') if int(r['j'])==j and int(r['k'])==k)
    assert hashlib.sha256(d.tobytes()).hexdigest()==t['sha']
    y,x=np.indices(d.shape[1:])
    return f['l'],(x-f['x'])*.2,(y-f['y'])*.2,d.astype(float)
def fit(j,k,line):
    l,x,y,d=load(j,k)
    center=line*(2.432 if k==9065 else 1.4956)
    mask=np.abs(l-center)
    ref=(mask>13)&(mask<36)
    r=np.hypot(x,y)
    sci=d-np.nanmedian(d[:,(r>1.6)&(r<2.5)],axis=1)[:,None,None]
    aper=r<.8
    f=np.nansum(sci[:,aper],axis=1)
    err=mad(f[ref],scale='normal')
    def spectral(p):
        u,s,h,b,m=p
        return h*np.exp(-.5*((l-u)/s)**2)+b+m*(l-center)-f
    p=least_squares(spectral,[center,1.7,max(f[mask<5]),np.median(f[ref]),0],bounds=([center-3,.65,-np.inf,-np.inf,-np.inf],[center+3,4,np.inf,np.inf,np.inf]),loss='soft_l1',f_scale=err)
    u,s,h,bg,m=p.x
    prof=np.exp(-.5*((l-center)/1.65)**2)
    im=(prof@(sci-np.nanmedian(sci[ref],axis=0)).reshape(len(l),-1)).reshape(x.shape)
    def spatial(p):
        dx,dy,sig,amp,b=p
        return (amp*np.exp(-.5*((x-dx)**2+(y-dy)**2)/sig**2)+b-im)[r<1.35]
    q=least_squares(spatial,[0,0,.35,max(im[r<.5]),0],bounds=([-.5,-.5,.1,0,-np.inf],[.5,.5,.9,np.inf,np.inf]),loss='soft_l1',f_scale=mad(im.ravel(),scale='normal'))
    dx,dy,sig,amp,b=q.x
    total=np.sum((f-bg-m*(l-center))*prof)*1.25*np.sqrt(2)
    control=np.array([np.sum((f-bg-m*(l-center))*np.roll(prof,t))*1.25*np.sqrt(2) for t in range(-27,28) if abs(t)>9])
    return dict(j=j,k=k,line=line,z=u/line-1,wave=u,width=s,height=h,noise=err,spec_bound=int(np.any(p.active_mask)),flux=h*s*np.sqrt(2*np.pi),fixed_flux=total,control=mad(control,scale='normal'),dx=dx,dy=dy,fwhm=2.35482*sig,bound=int(np.any(q.active_mask))),[dict(j=j,k=k,wave=w,flux=val,baseline=base) for w,val,base in zip(l,f,bg+m*(l-center))]
def main():
    t=[fit(j,k,line) for k,line in keys for j in range(4)]
    save('fits.csv',[r for r,_ in t])
    save('lines.csv',[r for _,data in t for r in data])
    h=np.array([[r['z'] for r,_ in t if r['k']==k] for k in [7488,7417,7270]])
    z=np.mean(h[0])
    save('distance.csv',[dict(z=z,scatter=np.std(h[0],ddof=1),z4959=h[1].mean(),zHb=h[2].mean(),model='Planck18',luminosity_Gpc=Planck18.luminosity_distance(z).to_value('Gpc'),angular_Gpc=Planck18.angular_diameter_distance(z).to_value('Gpc'),lookback_Gyr=Planck18.lookback_time(z).value,kpc_per_arcsec=Planck18.kpc_proper_per_arcmin(z).value/60)])
if __name__=='__main__':main()
