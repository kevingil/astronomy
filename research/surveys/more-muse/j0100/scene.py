from single import *
from align import camera
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
def show(ax):
    y,x=np.mgrid[-2.5:2.51:.02,-2.5:2.51:.02]
    scale=3600*np.cos(np.deg2rad(dec))
    for axis,band in zip(ax,['f115w','f200w','f356w']):
        d,w0,x0,y0=camera(band)
        px,py=w0.all_world2pix(ra-x/scale,dec+y/3600,0)
        val=map_coordinates(gaussian_filter(d,.9),[py-y0,px-x0],order=1)
        sigma=mad(val.ravel(),scale='normal')
        axis.imshow(np.arcsinh((val-np.median(val))/sigma),vmin=-1.3,vmax=3.8,cmap='gray',extent=(-2.5,2.5,-2.5,2.5),origin='lower')
        for t in cat:
            if band not in t['product']:continue
            u,v=(ra-float(t['ra']))*scale,(float(t['dec'])-dec)*3600
            if max(abs(u),abs(v))<2.4:axis.plot(u,v,'+',color='cyan')
        axis.add_patch(plt.Circle((0,0),.3,fill=False,color='orange'))
        axis.set_title(band.upper())
if __name__=='__main__':
    fig,ax=plt.subplots(1,3,figsize=(9.5,3.6))
    show(ax)
    fig.supxlabel('West (arcsec)')
    fig.supylabel('North (arcsec)')
    fig.tight_layout()
    fig.savefig('scene.png',dpi=105)
