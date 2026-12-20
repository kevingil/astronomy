from field import *
if __name__=='__main__':
    fig,axes=plt.subplots(2,4,figsize=(10,5.25),layout='constrained')
    for j,r in enumerate(read('uv.csv')):
        ra,dec=float(r['ra']),float(r['dec'])
        for i,band in enumerate(['f070w','f090w']):
            ax=axes[i,j]
            z,w,u,v=camera(band)
            y,x=np.mgrid[-2.1:2.11:.025,-2.1:2.11:.025]
            p,q=w.all_world2pix(ra-x/3600/np.cos(np.deg2rad(dec)),dec+y/3600,0)
            d=map_coordinates(gaussian_filter(np.nan_to_num(z),1.),[q-v,p-u],order=1)
            a=np.arcsinh((d-np.median(d))/median_abs_deviation(d.ravel(),scale='normal'))
            ax.imshow(a,origin='lower',cmap='gray',vmin=-1.6,vmax=4.8,extent=[-2.1,2.1,-2.1,2.1])
            ax.add_patch(plt.Circle((0,0),.32,fill=False,color='orange',lw=.95))
            ax.set_title(f"{band.upper()}   {float(r['wave']):g} Å")
            ax.axis('off')
    fig.savefig('uv.png',dpi=100)
