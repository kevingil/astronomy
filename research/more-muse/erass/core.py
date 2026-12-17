"""Measure registered continuum positions between the two bright images."""
from frame import *
from scipy.ndimage import gaussian_filter,maximum_filter
def cutout(path):
    f=np.load(path)
    w=WCS(fits.Header.fromstring(f['h'].item())).celestial
    y,x=np.mgrid[-77:78,-77:78]*.025
    a,b=sky(x,y)
    u,v=w.all_world2pix(a,b,0)
    m=map_coordinates(f['m'],[v-float(f['y']),u-float(f['x'])],order=1,cval=np.nan)
    centers=[]
    for key in 'AB':
        p,q=relative(*targets[key])
        i,j=np.unravel_index(np.nanargmax(np.where(np.hypot(x-p,y-q)<.18,m,np.nan)),m.shape)
        h,k,s=fit(m,j,i)
        centers.append(complex(h,k))
    g=(centers[0]-centers[1])/(2*complex(*relative(*targets['A'])))
    z=sum(centers)/2+g*(x+1j*y)
    a=map_coordinates(m,[z.imag,z.real],order=1,cval=np.nan)
    return x,y,a,g
def measure():
    fig,axes=plt.subplots(2,3,figsize=(10,7),layout='constrained')
    rows=[]
    for ax,path in zip(axes.flat,sorted(dest.glob('hst*.npz'))):
        x,y,a,g=cutout(path)
        z=gaussian_filter(a,1.5)
        z-=gaussian_filter(np.nan_to_num(a),7)
        keep=(np.hypot(x,y-.55)<.76)&(z==maximum_filter(z,9))
        s=mad(z[np.isfinite(z)],scale='normal')
        name=path.name.split('_')
        ax.imshow(np.arcsinh(z/s),vmin=-2.5,vmax=4,cmap='gray',origin='lower',extent=[-1.9375,1.9375]*2)
        ax.set_title(' '.join([name[n] for n in (1,2,5)]))
        for i,j in sorted(np.argwhere(keep),key=lambda p:-z[tuple(p)])[:5]:
            px,py=x[i,j],y[i,j]
            ra,dec=sky(px,py)
            ax.add_patch(plt.Circle((px,py),.095,fill=False,ec='orange',lw=.9))
            rows.append(dict(name=path.name,x=px,y=py,ra=ra,dec=dec,contrast=z[i,j]/s))
        ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4))
    axes.flat[-1].set_visible(False)
    fig.savefig('core.png',dpi=105)
    save('core.csv',rows)
if __name__=='__main__':measure()
