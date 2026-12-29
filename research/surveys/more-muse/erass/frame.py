"""Use Gaia quasar positions to register each MUSE block via a similarity transform."""
from locate import *
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
scale=.02542
alpha,delta=np.mean([targets['A'],targets['B']],axis=0)
cos=np.cos(np.deg2rad(delta))
def sky(x,y):return alpha-x/3600/cos,delta+y/3600
def relative(a,b):return (alpha-a)*3600*cos,(b-delta)*3600
def fit(m,x0,y0):
    y,x=np.mgrid[-7:8,-7:8]
    a=m[y+int(y0),x+int(x0)]
    z=(a-np.nanmedian(a))/np.nanmax(a)
    def loss(p):
        dx,dy,s,amp,bg=p
        model=amp*(1+((x-dx)**2+(y-dy)**2)/s**2)**-2.5+bg
        return (model-z)[np.isfinite(z)]
    r=least_squares(loss,[0,0,4,1,0],bounds=([-2,-2,.7,.1,-1],[2,2,15,4,1]),loss='soft_l1',f_scale=.03)
    dx,dy,s,h,c=r.x
    return float(x0)+dx,float(y0)+dy,2*s*np.sqrt(2**.4-1)*scale
def transform(j):
    f=np.load(dest/f'ref-{j}.npz')
    m=f['m']
    w=WCS(fits.Header.fromstring(f['h'].item())).celestial
    p=[fit(m,float(t['x']),float(t['y'])) for t in read('peaks.csv') if int(t['j'])==j and int(t['rank'])<2]
    x,y,s=p[0];u,v,t=p[1]
    xa,ya=relative(*targets['A'])
    ratio=((x-u)+1j*(y-v))/(2*(xa+1j*ya))
    cx,cy=(x+u)/2,(y+v)/2
    ra,dec=w.all_pix2world(cx,cy,0)
    return dict(j=j,x=cx,y=cy,ra=float(ra),dec=float(dec),ratio_real=ratio.real,ratio_imag=ratio.imag,scale=1/abs(ratio),angle=np.angle(ratio,deg=True),fwhm_a=s,fwhm_b=t)
def coords(t,w,x,y):
    cx,cy=w.all_world2pix(float(t['ra']),float(t['dec']),0)
    z=(float(t['ratio_real'])+1j*float(t['ratio_imag']))*(x+1j*y)
    return cx+z.real,cy+z.imag
def diagram(rows):
    y,x=np.mgrid[-3.3:3.301:.02,-3.3:3.301:.02]
    a,b=sky(x,y)
    fig,ax=plt.subplots(1,3,figsize=(12.6,4.3),layout='constrained')
    for panel,band in zip(ax,['f606w','f814w','MUSE']):
        if band=='MUSE':
            z=[]
            for t in rows:
                f=np.load(dest/('ref-'+str(t['j'])+'.npz'))
                w=WCS(fits.Header.fromstring(f['h'].item()))
                u,v=coords(t,w,x,y)
                z.append(map_coordinates(f['m'],[v,u],order=1,cval=np.nan))
            image=np.nanmedian(z,axis=0)
        else:
            f=np.load(next(dest.glob('hst_17444_01*'+band+'*fits.npz')))
            w=WCS(fits.Header.fromstring(f['h'].item())).celestial
            u,v=w.all_world2pix(a,b,0)
            image=map_coordinates(f['m'],[v-float(f['y']),u-float(f['x'])],order=1,cval=np.nan)
        z=(image-np.nanmedian(image))/mad(image.ravel(),scale='normal',nan_policy='omit')
        panel.imshow(np.arcsinh(z),origin='lower',extent=(-3.3,3.3,-3.3,3.3),vmin=-1.6,vmax=7.5,cmap='gray')
        panel.set_title(band.upper())
        panel.set_xlabel('West (arcsec)')
        for key,pt in targets.items():
            dx,dy=relative(*pt)
            panel.add_patch(plt.Circle((dx,dy),.19,fill=False,color='#e6ae34',lw=1.2))
            panel.text(dx+.24,dy+.07,key,fontsize=9,color='#ffb92e')
    ax[0].set_ylabel('North (arcsec)')
    fig.savefig('registration.png',dpi=100)
if __name__=='__main__':
    rows=[transform(j) for j in range(6)]
    save('registration.csv',rows)
    diagram(rows)
