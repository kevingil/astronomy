"""Check for separate peaks outside the constrained centroid windows."""
from screen import *
from fit import image
import matplotlib.pyplot as plt
from scipy.ndimage import map_coordinates
from align import camera
def plot():
    rows=[]
    trials={int(t['id']):t for t in read('tests.csv') if int(t['id']) in [0,3,4,6,8]}
    a,b=float(trials[0]['ra']),float(trials[0]['dec'])
    scale=3600*np.cos(np.deg2rad(b))
    coords={i:((a-float(t['ra']))*scale,(float(t['dec'])-b)*3600) for i,t in trials.items()}
    y,x=np.mgrid[-2:4.81:.04,-3:3.81:.04]
    m,w0,x0,y0=camera('f150w2')
    p,q=w0.all_world2pix(a-x/scale,b+y/3600,0)
    direct=map_coordinates(m,[q-y0,p-x0],order=1)
    offset={int(r['j']):r for r in read('early-offsets.csv')+read('late-offsets.csv')}
    fig,axes=plt.subplots(1,3,figsize=(12,4.5))
    maps=[direct]
    for phase,group in [('early',early),('late',late)]:
        planes=[]
        for j in group:
            v,d,w0=load(j,8550)
            im=image(v,d,5006.84*1.7616)
            p,q=w0.all_world2pix(a-x/scale,b+y/3600,0)
            plane=map_coordinates(im,[q-float(offset[j]['dy']),p-float(offset[j]['dx'])],order=1,cval=np.nan)
            planes.append(plane)
        combined=np.nanmean(planes,axis=0)
        maps.append(combined)
        for i,(u,h) in coords.items():
            r=np.hypot(x-u,y-h)
            py,px=np.unravel_index(np.nanargmax(np.where(r<=1.7,combined,np.nan)),r.shape)
            rows.append(dict(phase=phase,trial=i,west=u,north=h,brightest_west=x[py,px],brightest_north=y[py,px],
                shift=r[py,px],relative=np.nanmean(combined[r<=.2])/combined[py,px]))
    for ax,img,title in zip(axes,maps,['Webb F150W2','Early [O III]','Later [O III]']):
        background=np.hypot(x,y)>2
        rms=mad(img[background],scale='normal',nan_policy='omit')
        ax.imshow(np.arcsinh((img-np.nanmedian(img[background]))/rms),origin='lower',extent=(-3,3.8,-2,4.8),vmin=-1,vmax=5.5,cmap='magma')
        for i,(u,h) in coords.items():
            ax.add_patch(plt.Circle((u,h),.26,fill=False,color='cyan'))
            ax.text(u+.27,h+.18,str(i),color='cyan',fontsize=10)
        ax.set_title(title)
    fig.supxlabel('West of trial 0 (arcsec)')
    fig.supylabel('North of trial 0 (arcsec)')
    fig.tight_layout()
    fig.savefig('wings.png',dpi=116)
    save('wings.csv',rows)
if __name__=='__main__':plot()
