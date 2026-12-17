from obtain import *
from morph import fit_stamp,stars
from scipy.ndimage import map_coordinates,gaussian_filter,maximum_filter
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
def measure():
    m,h=fits.getdata(cache/'VIS.fits',header=True)
    w=WCS(h).celestial
    cat=next(r for r in read(base/'legacy.csv') if r['id']=='84' and r['release']=='11' and r['objid']=='10305')
    x,y=w.all_world2pix(ra,dec,0)
    u,v=w.all_world2pix(float(cat['ra']),float(cat['dec']),0)
    i,j=int(np.rint(y)),int(np.rint(x))
    out=[]
    for r in [6,8,10]:
        dy,dx=np.mgrid[-r:r+1,-r:r+1]
        sel=dx**2+dy**2<=r*r
        for deg in [1,2]:
            p,g,b,err,a=fit_stamp(m,i,j,r,deg)
            for k,(sx,sy) in enumerate(stars):
                e,_,bg,_,img=fit_stamp(m,sy,sx,9,2)
                psf=map_coordinates(img-bg,[dy+i-v+9+e[1],dx+j-u+9+e[0]],order=3)
                psf/=psf.sum()
                B=np.stack([np.ones_like(dx),dx,dy,dx**2,dy**2,dx*dy])[:3*deg]
                def model(t):
                    cx,cy,amp,s,q,rho=t[:6]
                    l,n=(dx-cx)/s,(dy-cy)/q
                    return amp*np.exp(-.5*(l*l+n*n-2*rho*l*n)/(1-rho*rho))+np.einsum('k,kij->ij',t[6:-1],B)+t[-1]*psf
                upper=[2,2,.2,4,4,.85]+[1]*len(B)+[1]
                lower=[-2,-2,0,.5,.5,-.85]+[-1]*len(B)+[-1]
                t=least_squares(lambda t:(model(t)-a)[sel],np.r_[p,0],bounds=(lower,upper))
                out.append(dict(radius=r,degree=deg,star=k,flux_njy=t.x[-1]*10**((31.4-h['MAGZERO'])/2.5),sse_before=err,sse_after=np.sum(t.fun**2)))
                if (r,deg,k)==(8,2,0):
                    fig,axes=plt.subplots(1,4,figsize=(10,3.1),layout='constrained')
                    for ax,z,name in zip(axes,[a-b,g,a-b-g,a-model(t.x)],['Euclid VIS','Resolved fit','Residual','Two-source residual']):
                        lim=.004 if 'esidual' in name else .017
                        ax.imshow(z,origin='lower',extent=(-.85,.85,-.85,.85),cmap='RdBu_r',vmin=-lim,vmax=lim)
                        ax.plot(.1*(u-j),.1*(v-i),'+',c='k')
                        ax.scatter([.1*(x-j)],[.1*(y-i)],facecolors='none',edgecolors='limegreen')
                        ax.set_title(name)
                        ax.set_xlabel('West (″)')
                    axes[0].set_ylabel('North (″)')
                    fig.savefig('second.png',dpi=115)
    save('second.csv',out)
if __name__=='__main__':measure()
