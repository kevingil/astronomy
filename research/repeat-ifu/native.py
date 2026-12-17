from line_search import *
from scipy.optimize import least_squares
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
def profile(v,g,line):
    vel=(v/line-1)*299792.458
    keep=(abs(vel)<1600)&np.isfinite(g)
    side=(abs(vel)>540)&(abs(vel)<2600)&np.isfinite(g)
    bg=np.median(g[side])
    rms=mad(g[side],scale='normal')
    y=(g-bg)/rms
    def model(p):
        m,w,a,b,slope=p
        return b+slope*vel+a*np.exp(-.5*((vel-m)/w)**2)
    p=least_squares(lambda p:(model(p)-y)[keep],[0,100,4,0,0],
                     bounds=([-200,42,0,-np.inf,-np.inf],[200,300,np.inf,np.inf,np.inf])).x
    return p,vel,y,model(p),rms
def analyze(i,t,phase,axes):
    p,h,a,w,v=load(i,phase)
    z=float(t['z'])
    cx,cy=w.all_world2pix(float(t['ra']),float(t['dec']),0)
    xx,yy=np.meshgrid(np.arange(a.shape[2]),np.arange(a.shape[1]))
    rr=np.hypot(xx-cx,yy-cy)
    cont=np.nanmedian(a[::3],axis=0)
    cont[np.isfinite(a).mean(0)<.8]=np.nan
    qx,qy=w.all_world2pix(p['TARG_RA'],p['TARG_DEC'],0)
    r=np.hypot(xx-qx,yy-qy)
    sy,sx=np.unravel_index(np.nanargmax(np.where(r<6,cont,np.nan)),cont.shape)
    star=np.hypot(xx-sx,yy-sy)
    sky=(rr>=3.5)&(rr<6)&(star>6)
    g=np.nanmean(a[:,rr<2.1],axis=1)-np.nanmedian(a[:,sky],axis=1)
    l=rest[0]*(1+z)
    on=abs(v/l-1)<.00081
    off=(abs(v/l-1)>.002)&(abs(v/l-1)<.005)
    m=np.nanmean(a[on],axis=0)-np.nanmean(a[off],axis=0)
    ey,ex=np.unravel_index(np.nanargmax(np.where(rr<=2.6,m,np.nan)),m.shape)
    print(i,phase,'quasar',sx,sy,'gas',ex,ey,'sep',round(star[ey,ex]*.1,2),flush=True)
    for ax,f in zip(axes[:2],[cont,m]):
        ok=(star>6)&(star<16)
        rms=mad(f[ok],scale='normal',nan_policy='omit')
        ax.imshow(np.arcsinh((f-np.nanmedian(f[ok]))/rms),origin='lower',cmap='magma',vmin=-1,vmax=4)
        ax.add_patch(plt.Circle((cx,cy),2.1,fill=False,color='cyan',lw=1))
        ax.plot(sx,sy,'+',color='white')
        ax.set(xlim=(sx-19,sx+19),ylim=(sy-19,sy+19),xticks=[],yticks=[])
    axes[0].set_ylabel(f"{t['field']}\n{phase}")
    rows=[]
    for j,(name,lam) in enumerate(zip(['OIII','weak','Hb','Ha'],rest)):
        pars,vel,y,model,rms=profile(v,g,lam*(1+z))
        m0,sigma,amp=pars[:3]
        ax=axes[j+2]
        ax.step(vel,y,where='mid',color='#08667b',lw=1.1)
        ax.plot(vel,model,color='#d3481f',lw=1.4)
        mask=abs(vel)<800
        ax.set(xlim=(-800,800),ylim=(-4,max(5,np.nanmax(y[mask])+1)))
        ax.axvline(0,ls=':',color='.6')
        rows.append(dict(idx=i,phase=phase,field=t['field'],line=name,trial_ra=t['ra'],trial_dec=t['dec'],star_x=sx,star_y=sy,peak_x=ex,peak_y=ey,
             sep_arcsec=round(star[ey,ex]*.1,3),z=round((1+z)*(1+m0/299792.458)-1,7),velocity=round(m0,1),width=round(sigma,2),
             peak_mad=round(amp,2),flux_proxy=round(amp*rms*sigma/lam*1e4,3)))
    return rows

if __name__=='__main__':
    fig,ax=plt.subplots(4,6,figsize=(14,8))
    rows=[]
    for i in [4,8]:
        t=next(q for q in read('results.csv') if q['idx']==str(i) and q['repeat']=='1')
        for phase in ['early','late']:
            rows.extend(analyze(i,t,phase,ax[len(rows)//4]))
    for a,title in zip(ax[0],['Continuum','[O III] 5008','[O III] 5008','[O III] 4960','Hβ','Hα']):a.set_title(title)
    fig.supxlabel('Native channel velocity relative to trial (km/s) for spectra')
    fig.tight_layout()
    fig.savefig('quasars.png',dpi=110)
    save('native.csv',rows)
