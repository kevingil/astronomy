import gather
from align import camera
from screen import *
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
def display():
    tests=[r for r in read('tests.csv') if r['repeat']=='1' and r['sign']=='1']
    axes_count=(len(tests)+2)//3
    if not axes_count:return
    fig,axes=plt.subplots(axes_count,min(3,len(tests)),figsize=(4*min(3,len(tests)),4.15*axes_count),squeeze=False)
    ims=[camera(n) for n in ['f150w2','f814w']]
    for axis,t in zip(axes.ravel(),tests):
        a,b=float(t['ra']),float(t['dec'])
        scale=3600*np.cos(np.deg2rad(b))
        y,x=np.mgrid[-2:2.01:.02,-2:2.01:.02]
        colors=[]
        for m,w0,x0,y0 in ims:
            px,py=w0.all_world2pix(a-x/scale,b+y/3600,0)
            d=map_coordinates(gaussian_filter(m,1.1),[py-y0,px-x0],order=1)
            colors.append(np.clip(np.arcsinh((d-np.nanmedian(d))/(.02 if len(colors)==0 else .003))/5.3,0,1))
        r,h=colors
        axis.imshow(np.stack([r,.5*(r+h),h],axis=-1),origin='lower',extent=(-2,2,-2,2))
        for p in cat:
            if 'f150w2' not in p['product']:continue
            u,v=(a-float(p['ra']))*scale,(float(p['dec'])-b)*3600
            if max(abs(u),abs(v))<1.95:axis.plot(u,v,'+',color='#24c9ff',ms=6)
        axis.add_patch(plt.Circle((0,0),.27,fill=False,color='orange'))
        axis.set_title(f"Trial {t['id']}   z ≈ {t['z']}")
    for axis in axes.ravel()[len(tests):]:axis.axis('off')
    fig.supxlabel('West of trial (arcsec)')
    fig.supylabel('North of trial (arcsec)')
    fig.tight_layout()
    fig.savefig('repeat.png',dpi=112,bbox_inches='tight')
if __name__=='__main__':display()
