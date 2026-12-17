from find import *
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.stats import median_abs_deviation as mad
import matplotlib.pyplot as plt
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy.cosmology import Planck18
q=read('results.csv')[95]
assert q['id']=='95'
a,b=float(q['ra']),float(q['dec'])
dec=b-.27/3600
ra=a-.05/(3600*np.cos(np.deg2rad(b)))
def neighbors():
    pos=SkyCoord(ra,dec,unit='deg')
    c=SkyCoord([float(t['ra']) for t in uv.cat],[float(t['dec']) for t in uv.cat],unit='deg')
    r=pos.separation(c).arcsec
    return [dict(**uv.cat[i],sep=r[i],west=(ra-c.ra.deg[i])*3600*np.cos(np.deg2rad(b)),north=(c.dec.deg[i]-dec)*3600) for i in np.argsort(r) if r[i]<2.4]
def display():
    near=neighbors()
    save('neighbors.csv',near)
    fig,axes=plt.subplots(1,4,figsize=(13.2,3.65),layout='constrained')
    yy,xx=np.mgrid[-2.5:2.51:.025,-2.5:2.51:.025]
    for ax,key in zip(axes,['VIS','Y','J','H']):
        m,h=uv.fits.getdata(uv.cache/(key+'.fits'),header=True)
        w=WCS(h)
        x,y=w.all_world2pix(ra-xx/3600/np.cos(np.deg2rad(b)),dec+yy/3600,0)
        z=map_coordinates(gaussian_filter(m,.65),[y,x],order=1)
        bg=m[::4,::4]
        print(key,m.shape,x[100,100],y[100,100],np.median(bg),mad(bg.ravel(),scale='normal'),flush=True)
        ax.imshow(np.arcsinh((z-np.median(bg))/mad(bg.ravel(),scale='normal')),origin='lower',cmap='gray',extent=(-2.5,2.5,-2.5,2.5),vmin=-1,vmax=4.4)
        for r in near[:4]:
            ax.scatter([r['west']],[r['north']],marker='+',color='#37cfee',s=50)
        ax.add_patch(plt.Circle((0,0),.23,fill=False,color='#ffad00'))
        ax.set_title(key)
    axes[0].set_ylabel('North (arcsec)')
    fig.supxlabel('West (arcsec)')
    fig.savefig('direct.png',dpi=110)
if __name__=='__main__':display()
