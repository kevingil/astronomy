"""Trial 95 continuum residual after a single elliptical component and local sky."""
from direct import *
from morph import fit_stamp
from scipy.ndimage import gaussian_filter
def model():
    q=read('distance.csv')[0]
    fig,axs=plt.subplots(2,3,figsize=(10,7),layout='constrained')
    rows=[]
    for band,axes in zip(['VIS','Q1'],axs):
        m,h=uv.fits.getdata(uv.cache/(band+'.fits'),header=True)
        w=WCS(h);x,y=w.all_world2pix(float(q['ra']),float(q['dec']),0)
        j,i=round(x.item()+2),round(y.item()-3)
        big=24
        orig=m[i-big:i+big+1,j-big:j+big+1]
        for r in [6,8,10]:
            for deg in [1,2]:
                p,g,b,sse,stamp=fit_stamp(m,i,j,r,deg)
                yy,xx=np.mgrid[-r:r+1,-r:r+1]
                inside=np.hypot(xx+j-x,yy+i-y)<=1.5
                back=np.hypot(xx,yy)<=r
                res=stamp-g-b
                control=back&(np.hypot(xx-p[0],yy-p[1])>=3)&(~inside)
                rows.append(dict(band=band,r=r,degree=deg,flux=np.mean(res[inside]),scatter=mad(res[control],scale='normal'),pixels=np.sum(inside),fraction=np.sum(res[inside])/np.sum((stamp-b)[inside])))
                if r==10 and deg==1:
                    for ax,z,k,label in zip(axes,[orig,stamp,res],[big,r,r],['Wide view','Bright component','Fit residual']):
                        u,v=j-x,i-y
                        ext=np.array([u-k-.5,u+k+.5,v-k-.5,v+k+.5])*.1
                        ax.imshow(np.arcsinh((z-(.01 if ax!=axes[-1] else 0))/.003),vmin=-2 if ax==axes[-1] else -1,vmax=2 if ax==axes[-1] else 5.7,cmap='RdBu_r' if ax==axes[-1] else 'gray',origin='lower',extent=ext)
                        ax.add_patch(plt.Circle((0,0),.15,fill=False,color='#f2ae00',lw=1.4))
                        ax.scatter((u+p[0])*.1,(v+p[1])*.1,color='#21cbe7',marker='+')
                        if band=='VIS':ax.set_title(label)
                    axes[0].set_ylabel(band+'    North (arcsec)')
    save('light.csv',rows)
    fig.supxlabel('West (arcsec)')
    fig.savefig('light.png',dpi=112)
if __name__=='__main__':model()
