from local import *
from scipy.ndimage import map_coordinates,gaussian_filter
def review():
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    yy,xx=np.mgrid[-2:2:201j,-2.5:1.5:201j]
    u,v=WCS(h).all_world2pix(ra-xx/3600/np.cos(np.deg2rad(dec)),dec+yy/3600,0)
    img=map_coordinates(m,[v,u],order=1)
    grids={}
    spectra={}
    rows=[]
    centers=lines[:3]*1.3834
    for j in range(4):
        z=np.load(cache/f'star83-{j}.npz')
        wave,d,x,y=[z[k] for k in ['v','d','x','y']]
        r=np.hypot(x,y)
        s=np.hypot(x-dx,y-dy)
        outer=(r>1)&(r<1.55)
        inner=d[:,r<.62].mean(axis=1)
        bg=d[:,outer].mean(axis=1)
        profiles={'Original':inner-bg,'Away':inner-d[:,outer&(s>1.5)].mean(axis=1),'Reflected':inner-d[:,np.hypot(x-2*dx,y-2*dy)<.62].mean(axis=1),'Neighbor':d[:,s<.48].mean(axis=1)-d[:,s>2.8].mean(axis=1)}
        for width in [.36,.5]:
            use=(r<2.4)|(s<2.2)
            A=np.stack([np.exp(-.5*(r/width)**2),np.exp(-.5*(s/(width+.09))**2),x,y,x**0],axis=-1)[use]
            t=np.linalg.lstsq(A,d[:,use].T,rcond=None)[0][0]
            profiles['Joint %.2f'%width]=t
        for name,flux in profiles.items():
            vals=[]
            for c in centers:
                dl=abs(wave-c)
                vals.append(flux[(dl>12)&(dl<24)].mean()-flux[dl<4].mean())
            rows.append(dict(j=j,method=name,continuum=np.nanmedian(flux[(wave>5350)&(wave<5700)]),K=vals[0],H=vals[1],Hd=vals[2]))
            spectra.setdefault(name,[]).append((wave,flux))
        for c in centers:
            dl=abs(wave-c)
            a=d[(dl>12)&(dl<24)].mean(axis=0)-d[dl<4].mean(axis=0)
            g=map_coordinates(gaussian_filter(a,.9),[(yy-y[0,0])/.2,(xx-x[0,0])/.2],order=1)
            grids.setdefault(c,[]).append(g)
    save('local.csv',rows)
    fig=plt.figure(figsize=(11,6.7),layout='constrained')
    axes=fig.add_gridspec(2,4)
    for k,title in enumerate(['Euclid VIS','K · 5442 Å','H · 5490 Å','Hδ · 5674 Å']):
        ax=fig.add_subplot(axes[0,k])
        if k==0:a=np.arcsinh(img/.002);scale={}
        else:
            a=np.mean(grids[centers[k-1]],axis=0)
            b=np.percentile(abs(a),99)
            scale=dict(vmin=-b,vmax=b)
        ax.imshow(a,origin='lower',extent=(-2.5,1.5,-2,2),cmap='RdBu_r' if k else 'magma',**scale)
        ax.scatter([0],[0],edgecolors='limegreen',facecolors='none',s=120)
        ax.plot(dx,dy,'+',color='k' if k else 'cyan',ms=10)
        ax.set_title(title)
        ax.set_xlabel('West (″)')
    grid=np.arange(5360,5730,1.25)
    ax=fig.add_subplot(axes[1,:])
    for i,name in enumerate(['Neighbor','Original','Away','Joint 0.36']):
        f=np.mean([np.interp(grid,w,z) for w,z in spectra[name]],axis=0)
        f=gaussian_filter1d(f,2)
        f=(f-np.median(f))/np.std(f)
        ax.plot(grid,f-6*i,label=name,lw=1.4)
    for c in centers:ax.axvline(c,color='0.25',ls='--',lw=.9)
    ax.set(xlabel='Air wavelength (Å)',ylabel='Scaled spectra with offsets')
    ax.legend(loc='center left',bbox_to_anchor=(1,0.5))
    fig.savefig('local.png',dpi=104)
if __name__=='__main__':review()
