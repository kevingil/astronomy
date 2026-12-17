"""Inspect independent HST exposures in the same tangent plane as optical trial 2."""
from field2 import *
from scipy.ndimage import maximum_filter
from scipy.optimize import minimize
y,x=np.mgrid[-7:7.01:.025,-7:7.01:.025]
def individual(t):
    f=np.load(dest/(t['name']+'.npz'))
    d=f['m'].astype(float)
    bad=(f['dq']&~(32|16|8))!=0
    d[bad]=np.nan
    if t['units']=='ELECTRONS':d/=float(t['exptime'])
    return d
def coadd(band):
    f=np.load(next(dest.glob('*'+band.lower()+'*dr?.fits.npz')))
    w=WCS(fits.Header.fromstring(f['h'].item())).celestial
    u,v=w.all_world2pix(a-x/3600/c,b+y/3600,0)
    return map_coordinates(f['m'],[v-float(f['y']),u-float(f['x'])],order=1)
def norm(d):
    med=np.nanmedian(d)
    return (d-med)/mad(d.ravel(),scale='normal',nan_policy='omit')
def smooth(d,s):
    ok=np.isfinite(d)
    return gaussian_filter(np.nan_to_num(d),s)/np.maximum(gaussian_filter(ok.astype(float),s),.01)
def compare():
    fig,axes=plt.subplots(2,4,figsize=(14,7.3),layout='constrained')
    out=[]
    for line,band in enumerate(['F200LP','F140W']):
        m=coadd(band)
        group=[t for t in read('independent.csv') if t['filter']==band]
        for i,t in enumerate(group+[None]):
            if t is None:
                d=m
                label='Combined'
                dx=dy=0
                corr=1.
            else:
                d=individual(t)
                label=t['time']
                f,g=[np.clip(norm(smooth(a,2)),-3,10) for a in (d,m)]
                yy,xx=np.indices(f.shape)
                k=(np.hypot(x,y)>1.2)&(np.hypot(x,y)<6.5)&(xx%3==0)&(yy%3==0)
                def score(p):
                    u,v=p
                    z=map_coordinates(f,[yy[k]+v,xx[k]+u],order=1)
                    return -np.corrcoef(z,g[k])[0,1]
                p=minimize(score,[0,0],bounds=[(-8,8)]*2)
                dx,dy=p.x;corr=-p.fun
            z=norm(smooth(d,2.4))
            pos=(np.hypot(x-.025*dx,y-.025*dy-.1)<.275)&(z==maximum_filter(z,7))
            peaks=sorted(np.argwhere(pos),key=lambda p:-z[tuple(p)])
            if len(peaks):
                q,r=peaks[0]
                peak=z[q,r];xi=x[q,r]-dx*.025;yi=y[q,r]-dy*.025
            else:peak=xi=yi=np.nan
            out.append(dict(band=band,label=label,dx=dx,dy=dy,corr=corr,peak=peak,x=xi,y=yi))
            ax=axes[line,i]
            ax.imshow(np.arcsinh(z),origin='lower',extent=np.array([-7.0125,7.0125]*2)-.025*np.array([dx,dx,dy,dy]),vmin=-1.6,vmax=3.4,cmap='gray')
            ax.set(title=band+' '+label,xlim=(-1.1,1.1),ylim=(-1,1.2))
            ax.add_patch(plt.Circle((0,0),.28,fill=False,ec='#18cec7',lw=.95))
            if np.isfinite(peak):ax.scatter([xi],[yi],marker='+',c='orange',s=40)
    axes[0,-1].set_visible(False)
    axes[1,0].set_xlabel('West (arcsec)')
    axes[1,0].set_ylabel('North (arcsec)')
    fig.savefig('exposures.png',dpi=109)
    save('alignment.csv',out)
if __name__=='__main__':compare()
