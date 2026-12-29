from align import *
from scipy.ndimage import map_coordinates
from scipy.stats import median_abs_deviation
def view(band):
    z,w,u,v=camera(band)
    y,x=np.mgrid[-13:13:.035,-13:13:.035]
    p,q=w.all_world2pix(gs.a-x/3600/np.cos(np.deg2rad(gs.b)),gs.b+y/3600,0)
    d=map_coordinates(gaussian_filter(np.nan_to_num(z),1.),[q-v,p-u],order=1)
    return np.arcsinh((d-np.median(d))/median_abs_deviation(d.ravel(),scale='normal'))
if __name__=='__main__':
    fig,axes=plt.subplots(1,2,figsize=(10,5.4),layout='constrained')
    repeats=[t for t in read('tests.csv') if t['repeat']=='1' and t['sign']=='1']
    for ax,band in zip(axes,['f070w','f090w']):
        ax.imshow(view(band),origin='lower',cmap='gray',vmin=-1.6,vmax=5.5,extent=[-13,13,-13,13])
        ax.add_patch(plt.Rectangle((-11.2,-11.2),22.4,22.4,fill=False,color='cyan',lw=.8))
        ax.add_patch(plt.Circle((0,0),3,fill=False,ls='--',color='cyan',lw=.8))
        for r in repeats:
            cx=(gs.a-float(r['ra']))*3600*np.cos(np.deg2rad(gs.b))
            cy=(float(r['dec'])-gs.b)*3600
            color='orange' if r['sign']=='1' else 'magenta'
            ax.add_patch(plt.Circle((cx,cy),.45,color=color,fill=False))
            ax.text(cx+(-.95 if r['id']=='1' else .55),cy+.5,r['id'],fontsize=10,color='white',bbox=dict(boxstyle='round,pad=.11',fc='black',ec='none',alpha=.72))
        ax.set_title(band.upper())
        ax.set_xlabel('West offset (arcsec)')
    axes[0].set_ylabel('North offset (arcsec)')
    fig.savefig('footprint.png',dpi=120)
