"""Compare Euclid continuum, catalog positions and predicted MUSE line maps."""
from search import base,cache,read,np,reference,catalog,names,indices,sys
from retrieve import fits,WCS
from scipy.ndimage import map_coordinates, gaussian_filter
import matplotlib.pyplot as plt

def plot(rows,phase,output):
    c,tree=catalog()
    fig,axes=plt.subplots(len(rows),5,figsize=(12,2.55*len(rows)),squeeze=False)
    data={k:fits.getdata(cache/f'{k}.fits',header=True) for k in ['VIS','H']}
    for row,ax in zip(rows,axes):
        i,j=int(row['i']),int(row['j'])
        yy,xx=np.mgrid[-4:4.01:.05,-4:4.01:.05]
        ra,dec=reference().all_pix2world(j+xx/.4,i+yy/.4,0)
        nearby=tree.query_ball_point([j,i],10)
        for axis,key in zip(ax[:2],data):
            a,h=data[key]
            u,v=WCS(h).all_world2pix(ra,dec,0)
            image=map_coordinates(gaussian_filter(a,.6),[v,u],order=1)
            axis.imshow(np.arcsinh(image/(.001 if key=='VIS' else .28)),origin='lower',extent=(-4,4,-4,4),cmap='gray',vmin=-1,vmax=4)
            axis.set_title(f"{key}   #{row['id']}   z={row['z']}")
            if nearby:
                X,Y=(tree.data[nearby]-[j,i]).T*.4
                axis.scatter(X,Y,marker='+',color='cyan',s=22)
        order=np.argsort([-float(row[k]) for k in names])[:3]
        for axis,k in zip(ax[2:],order):
            l=indices(float(row['z']))[k]
            z=sum(np.load(cache/f'grid-{q}-{4800+225*(l//180)}.npy',mmap_mode='r')[l%180] for q in range(phase))/np.sqrt(phase)
            img=map_coordinates(z,[i+yy/.4,j+xx/.4],order=1,cval=np.nan)
            axis.imshow(img,origin='lower',extent=(-4,4,-4,4),cmap='inferno',vmin=-2,vmax=max(6,np.nanpercentile(img,99.5)))
            axis.set_title(f'{names[k]}   {4800+l*1.25:.2f} Å')
        for axis in ax:
            axis.add_patch(plt.Circle((0,0),.6,color='lime',fill=False,lw=.7))
            axis.set_xticks([-3,0,3])
            axis.set_yticks([-3,0,3])
    fig.tight_layout()
    fig.savefig(output,dpi=110)
    plt.close(fig)

if __name__=='__main__':
    phase=int(sys.argv[1])
    rows=read(base/('discoveries.csv' if phase==2 else 'validation.csv'))
    plot([rows[int(n)] for n in sys.argv[3:]],phase,sys.argv[2])
