"""Check the DR11 fit at both positions, bracketing sensitivity to neighbor residuals."""
from obtain import *
from scipy.ndimage import map_coordinates,gaussian_filter
from scipy.optimize import least_squares
import matplotlib.pyplot as plt
cat=fits.getdata(cache/'prior-tractorDR11')
def source(i):return cat[cat['objid']==i][0]
def stamp(b,k):
    f=np.load(cache/f'blend-{k}-{b}.npz')
    m=f['m']
    assert hashlib.sha256(m.tobytes()).hexdigest()==next(t for t in read('data.csv') if t['kind']==k and t['band']==b)['sub']
    w=WCS(fits.Header.fromstring(f['h'].item()))
    def pix(i):
        a,d=(ra,dec) if i==0 else (source(i)['ra'],source(i)['dec'])
        return np.array(w.all_world2pix(a,d,0))-[f['x'],f['y']]
    return m,pix
def study(b,star=9892):
    data,pix=stamp(b,'image')
    model,_=stamp(b,'model')
    inv,_=stamp(b,'invvar')
    x,y=pix(0)
    q,r=pix(10305)
    sx,sy=pix(star)
    i,j=round(y),round(x)
    yy,xx=np.mgrid[i-12:i+13,j-12:j+13]
    m,n=xx-x,yy-y
    rr=np.hypot(m,n)*.262
    dx,dy=pix(10246)
    sep=np.hypot(xx-dx,yy-dy)*.262
    mask=np.s_[i-12:i+13,j-12:j+13]
    bg=inv[mask]**.5
    # Estimate a circular Moffat profile above local light in the DR11 model.
    iy,ix=np.mgrid[:model.shape[0],:model.shape[1]]
    sel=np.hypot(ix-sx,iy-sy)<6.5
    rx,ry=ix[sel]-sx,iy[sel]-sy
    z=model[sel]/source(star)['flux_'+b]
    def moffat(x,y,width,beta):
        return (beta-1)/(np.pi*width**2)*(1+(x*x+y*y)/width**2)**(-beta)
    def loss(t):
        w,k,u,v,a,r,s=t
        return moffat(rx-u,ry-v,w,k)+a+r*rx+s*ry-z
    params=least_squares(loss,[4,3,0,0,0,0,0],loss='soft_l1',f_scale=.001,bounds=([1,1.3,-.5,-.5,-.1,-1,-1],[14,12,.5,.5,.1,1,1])).x
    width,beta=params[:2]
    def psf(x,y):
        return moffat(xx-x,yy-y,width,beta)
    p1=psf(q,r)
    p2=gaussian_filter(psf(x,y),.41)
    added=p1*source(10305)['flux_'+b]
    residual=data[mask]-model[mask]
    clean=residual+added
    rows=[]
    for exclusion in [.65,1.05,1.40]:
        for degree in [0,1]:
            good=(rr<1.75)&(sep>exclusion)&(bg>0)
            def fit(images):
                A=np.stack(images+[np.ones_like(m)]+([m,n] if degree else []),axis=-1)
                a=A[good]*bg[good,None]
                t=clean[good]*bg[good]
                z=np.linalg.lstsq(a,t,rcond=None)[0]
                return z,np.sum((a@z-t)**2)
            f1,c1=fit([p1])
            f2,c2=fit([p2])
            f12,c12=fit([p1,p2])
            rows.append(dict(band=b,star=star,fwhm=.524*width*np.sqrt(2**(1/beta)-1),beta=beta,exclude=exclusion,plane=degree,cat=source(10305)['flux_'+b]*3631,legacy=f1[0]*3631,euclid=f2[0]*3631,both_L=f12[0]*3631,both_E=f12[1]*3631,loss_L=c1,loss_E=c2,loss_both=c12,difference=c2-c1))
    return rows,[data[mask],model[mask],residual*bg,clean*bg,p2*bg*f2[0]],(x-j,y-i,q-j,r-i)
def run():
    rows=[]
    fig,axes=plt.subplots(4,5,figsize=(12,10),layout='constrained')
    for row,b in zip(axes,'griz'):
        t,panels,(x,y,q,r)=study(b)
        rows+=t+study(b,10665)[0]+study(b,10447)[0]
        for k,(ax,img) in enumerate(zip(row,panels)):
            ax.imshow(img,origin='lower',cmap='magma' if k<2 else 'RdBu_r',vmin=-.001 if k<2 else -2.7,vmax=.012 if k<2 else 2.7,extent=(-3.275,3.275,-3.275,3.275))
            ax.scatter([x*.262],[y*.262],edgecolors='lime',facecolors='none',s=68,lw=1.2)
            ax.scatter([q*.262],[r*.262],marker='+',c='turquoise' if k<2 else 'black',s=55)
            if k==0:ax.set_ylabel(b+'    North (″)')
            if b=='g':ax.set_title(['Observed','DR11 model','Residual','Source added back','Fit at Euclid'][k])
            if b=='z':ax.set_xlabel('West (″)')
    fig.savefig('scene.png',dpi=102)
    save('scene.csv',rows)
if __name__=='__main__':run()
