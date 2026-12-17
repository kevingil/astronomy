"""Compare the western light with empirical point sources in the identical exposures."""
from mirror import *
from scipy.ndimage import map_coordinates
def template(t,x,y,s):
    d=np.load(cache/(t['name']+'-'+t['label']+'.npz'))
    im=d['m'].astype(float)
    yy,xx=np.indices(im.shape)
    v,u=np.array(im.shape)//2
    for i in range(6):
        r=np.hypot(xx-u,yy-v)*s
        wt=np.nan_to_num(im)*np.exp(-.5*(r/.061)**2)
        u,v=np.average(xx,weights=wt),np.average(yy,weights=wt)
    bg=np.nanmedian(im[(r>1.8)&(r<2.4)])
    centered=map_coordinates(np.nan_to_num(im-bg),[y/s+v,x/s+u],order=3)
    return centered
def contrast(im,x,y,cx,cy,sig):
    r=np.hypot(x-cx,y-cy)
    vals=im-np.median(im[(r>.16)&(r<.27)])
    wt=np.exp(-.5*(r/sig)**2)
    return np.sum(np.nan_to_num(vals)*wt)/np.sum(wt*wt)
if __name__=='__main__':
    fig,axes=plt.subplots(2,3,figsize=(11,6))
    rows=[]
    controls=[]
    for i,band in enumerate(['f115w','f200w','f356w']):
        name='jw02078-o003_t004_nircam_clear-'+band
        m,x,y,s,a,b=loadband(name)
        r=np.hypot(x,y)
        # Use native orientation from pixel gradients. A single local Jacobian suffices on each small cutout.
        dy,dx=np.indices(x.shape)
        eq=np.stack([x.ravel(),y.ravel(),np.ones(x.size)]).T
        qy,qx=np.linalg.lstsq(eq,np.c_[dy.ravel(),dx.ravel()],rcond=None)[0][-1]
        m-=np.nanmedian(m[(r>2)&(r<2.5)])
        core=r<.2
        refs=[]
        for t in read('stars.csv'):
            if t['name']!=name or t['error']:continue
            star=template(t,(dx-qx)*s,(dy-qy)*s,s)
            star*=np.sum(m[core])/np.sum(star[core])
            refs.append((t['label'],star))
        med=np.median([v for _,v in refs],axis=0)
        for label,ref in refs+[('median',med)]:
            diff=m-ref
            cov,u,v,amp=fit(diff,x,y,1.705,.061,.21,.103)
            p=fit(ref,x,y,0,0,.21,.055)[0]
            angles=2*np.pi*np.arange(48)/48
            aperture=.045 if i<2 else .074
            contrasts=np.array([contrast(diff,x,y,1.705*np.cos(t)-.061*np.sin(t),.061*np.cos(t)+1.705*np.sin(t),aperture) for t in angles])
            stat=(contrasts[0]-np.median(contrasts[1:]))/mad(contrasts[1:],scale='normal')
            rows.append(dict(band=band,label=label,west=round(u,4),north=round(v,4),height=round(amp,4),major=fwhm(cov)[0],minor=fwhm(cov)[1],
                psf_major=fwhm(p)[0],psf_minor=fwhm(p)[1],larger=int(sum(contrasts[1:]>=contrasts[0])),contrast=round(stat,2)))
            if label!='median':continue
            controls.extend(dict(band=band,angle=t*7.5,response=c) for t,c in enumerate(contrasts))
            for ax,d in zip(axes[:,i],[ref,diff]):
                sm=gaussian_filter(np.nan_to_num(d),.021/s)
                rms=mad(diff[(r>1.45)&(r<2.15)],scale='normal',nan_policy='omit')
                ax.pcolormesh(x,y,np.arcsinh(sm/rms),shading='auto',cmap='RdBu_r',vmin=-2.3,vmax=2.3)
                ax.set(xlim=(1.03,2.37),ylim=(-.65,.69),aspect='equal')
                ax.add_patch(plt.Circle((1.705,.061),.16,fill=False,color='#fbab0c',lw=1.5))
            axes[0,i].set_title(band.upper())
    axes[0,0].set_ylabel('Point source')
    axes[1,0].set_ylabel('Residual')
    fig.supxlabel('West of quasar (arcsec)')
    fig.supylabel('North of quasar (arcsec)')
    fig.tight_layout()
    fig.savefig('empirical.png',dpi=110)
    save('empirical.csv',rows)
    save('angles.csv',controls)
