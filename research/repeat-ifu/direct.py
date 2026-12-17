from camera import *
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from scipy.stats import median_abs_deviation as mad
from astropy.stats import sigma_clipped_stats
from scipy.spatial import cKDTree

def loadband(name):
    d=np.load(cache/(name+'.npz'))
    w=WCS(fits.Header.fromstring(d['h'].item())).celestial
    qx,qy=w.all_world2pix(36.110621,-47.19149,0)
    qx-=float(d['x'])
    qy-=float(d['y'])
    scale=np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))*3600
    m=d['m'].astype(float)
    y,x=np.indices(m.shape)
    r=np.hypot(x-qx,y-qy)*scale
    qy,qx=np.unravel_index(np.nanargmax(np.where(r<.25,m,np.nan)),m.shape)
    for _ in range(4):
        r=np.hypot(x-qx,y-qy)*scale
        weight=np.nan_to_num(m)*np.exp(-.5*(r/.061)**2)
        qx,qy=np.average(x,weights=weight),np.average(y,weights=weight)
    a,b=w.all_pix2world(qx+float(d['x']),qy+float(d['y']),0)
    u=-(w.pixel_scale_matrix[0,0]*(x-qx)+w.pixel_scale_matrix[0,1]*(y-qy))*3600
    v=(w.pixel_scale_matrix[1,0]*(x-qx)+w.pixel_scale_matrix[1,1]*(y-qy))*3600
    return m,u,v,scale,float(a),float(b)

if __name__=='__main__':
    fig,axes=plt.subplots(2,3,figsize=(11,6.6))
    for j,band in enumerate(['f115w','f200w','f356w']):
        name='jw02078-o003_t004_nircam_clear-'+band
        m,x,y,s,a,b=loadband(name)
        r=np.hypot(x,y)
        sm=gaussian_filter(m,.034/s)
        sky=(r>1.9)&(r<2.8)
        bg=np.median(sm[sky])
        rms=mad(sm[sky],scale='normal')
        sm=(sm-bg)/rms
        ny,nx=np.unravel_index(np.argmax(np.where(np.hypot(x-1.7,y)<.32,sm,-np.inf)),sm.shape)
        print(band,a,b,s,x[ny,nx],y[ny,nx],sm[ny,nx],flush=True)
        for ax,width,u in [(axes[0,j],2.6,.65),(axes[1,j],.75,1.7)]:
            ax.pcolormesh(x,y,np.arcsinh(sm),vmin=-1,vmax=4.3,cmap='gray',shading='auto')
            ax.add_patch(plt.Circle((1.7,0),.2,fill=False,color='orange',lw=1.25))
            ax.set(xlim=(u-width,u+width),ylim=(-width,width),aspect='equal')
        axes[0,j].set_title(band.upper())
    fig.supxlabel('West of quasar (arcsec)')
    fig.supylabel('North of quasar (arcsec)')
    fig.tight_layout()
    fig.savefig('j0224.png',dpi=120)
