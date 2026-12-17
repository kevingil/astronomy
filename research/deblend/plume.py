from track import *
from large import big
from astropy.cosmology import Planck18
from scipy.ndimage import map_coordinates
def draw():
    fig=plt.figure(figsize=(12,8.5),layout='constrained')
    grid=fig.add_gridspec(2,4,height_ratios=[1.55,1])
    y,x=np.mgrid[-16:3:.05,-9:4:.05]
    a,b,dir,pref,off=field('NE')
    cx,cy=origin('south')
    m,h=fits.getdata(dir/'VIS.fits',header=True)
    u,v=WCS(h).all_world2pix(a-(x+cx)/(3600*np.cos(np.deg2rad(b))),b+(y+cy)/3600,0)
    vis=map_coordinates(m,[v,u],order=1)
    with ThreadPoolExecutor(2) as pool:wide=np.stack(list(pool.map(big,range(4))))
    layers=[vis]
    for d in [wide[:2,0],wide[2:,0],wide[:,1]]:
        z=d.mean(axis=0)
        layers.append(map_coordinates(z,[(y+28)/.2,(x+15)/.2],order=1))
    for i,(z,name) in enumerate(zip(layers,['Euclid VIS','[O II] · early','[O II] · later','Hβ · all dates'])):
        ax=fig.add_subplot(grid[0,i])
        scale=mad(z[x<-6.5],scale='normal')
        g=np.arcsinh((z-np.nanmedian(z))/scale)
        ax.imshow(g,origin='lower',extent=(-9,4,-16,3),cmap='inferno',vmin=-1.8,vmax=5.8 if i==0 else 4.7)
        ax.set_title(name,fontweight='bold',fontsize=12)
        ax.set_xlabel('West (arcsec)')
        if not i:ax.set_ylabel('North (arcsec)')
        ax.plot(0,0,'+',c='#72efff',ms=10)
        ax.add_patch(plt.Circle((-5.2,-7.65),.68,fill=False,color='#72efff',lw=.9))
        s=np.sin(np.pi/12);c=np.cos(np.pi/12)
        for side in [-.85,.85]:
            r=np.array([2,14])
            ax.plot(-s*r+c*side,-c*r-s*side,ls='--',color='#efefef',lw=.85)
    ax=fig.add_subplot(grid[1,:2])
    rows=read('profiles.csv')
    for n,color,mark in [('O2','#127977','o'),('Hb','#AA4D29','s')]:
        for label in ['first','later']:
            t=[r for r in rows if r['group']==label and r['line']==n and r['bin'].isdigit() and int(r['bin'])<=13]
            ax.plot([float(r['bin']) for r in t],[float(r['velocity']) for r in t],color=color,marker=mark,mfc=color if label=='first' else 'white',ls='-' if label=='first' else '--',label=('[O II]' if n=='O2' else 'Hβ')+' · '+label)
    ax.set(xlabel='Projected offset (arcsec)',ylabel='Velocity relative to z = 0.431 (km/s)',xticks=range(3,14,2))
    ax.grid(alpha=.2);ax.legend(ncol=2,fontsize=8,loc='lower left')
    ax=fig.add_subplot(grid[1,2:])
    d=np.load(cache/'track-data.npz')
    for i in [0,2,4,5]:
        y=d['O2all'][i*24]
        y-=np.median(y[abs(samples)>13])
        ax.plot(samples,y/y.max()-1.4*[0,2,4,5].index(i),label=str(3+2*i)+'″',lw=1.7)
    for center in [3726.032,3728.815]:
        ax.axvline((center-lines['O2'])*1.431,color='0.55',lw=.95,ls=':')
    ax.set(xlabel='Offset in air wavelength from 5334 Å (Å)',ylabel='Scaled [O II] profiles with offsets',xlim=(-17,16))
    ax.legend(loc='upper right',fontsize=8)
    fig.savefig('plume.png',dpi=114)
    print(Planck18.luminosity_distance(.431),Planck18.kpc_proper_per_arcmin(.431).value/60,lines['O2']*1.431)
if __name__=='__main__':draw()
