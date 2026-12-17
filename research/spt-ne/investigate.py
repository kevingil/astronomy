from fit import *
from morph import fits,WCS,gaussian_filter
from scipy.ndimage import map_coordinates
import matplotlib.pyplot as plt
from continuum import linefree
from search import catalog
def maps(k):
    t=read(base/'discoveries.csv')[k]
    fig,axes=plt.subplots(2,4,figsize=(13,6.6))
    xx,yy=np.meshgrid(np.linspace(-4.1,4.1,165),np.linspace(-4.1,4.1,165))
    ra,dec=float(t['ra'])-xx/2394,float(t['dec'])+yy/3600
    cat,tree=catalog()
    ij=[int(t['j']),int(t['i'])]
    stars=tree.data[tree.query_ball_point(ij,11)]-ij
    for ax,name in zip(axes.flat,['VIS','Q1','Y','H','OII','Hb','weak','OIII']):
        if name not in rest:
            data,h=fits.getdata(cache/(name+'.fits'),header=True)
            i,j=WCS(h).all_world2pix(ra,dec,0)
            scale=dict(VIS=.001,Q1=.002,Y=.17,H=.2)[name]
            m=map_coordinates(gaussian_filter(data,.8),[j,i],order=1)/scale
            ax.scatter(*(.4*stars.T),marker='+',color='cyan',s=20)
        else:
            z=.4252 if k==116 else .41259
            stack=[]
            for block in range(4):
                v,a,x,y=arrays(k,block)
                diff=image(v,a,rest[name]*(1+z))
                sm=gaussian_filter(diff,.95,truncate=2)
                stack.append(map_coordinates(sm,[(yy-y[0,0])*5,(xx-x[0,0])*5],order=1))
            m=np.nansum(stack,axis=0)
            m/=mad(m.ravel(),scale='normal')
        ax.imshow(np.arcsinh(m),origin='lower',extent=(-4.1,4.1,-4.1,4.1),vmin=-1.2,vmax=3.5,cmap='magma' if name in rest else 'gray')
        ax.set_title(name)
        ax.add_patch(plt.Circle((0,0),.6,color='#1ce57c',fill=False,lw=.8))
    fig.tight_layout()
    fig.savefig(base/f'field-{k}.png',dpi=110)
if __name__=='__main__':
    maps(116)
    maps(84)
