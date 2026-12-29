"""Use the foreground star as an empirical width control on each HST image."""
from core import *
def width(path,key,ra,dec):
    f=np.load(path)
    w=WCS(fits.Header.fromstring(f['h'].item())).celestial
    x0,y0=w.all_world2pix(ra,dec,0)
    pixel=3600*np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))
    x0-=float(f['x']);y0-=float(f['y'])
    v,u=np.mgrid[-9:10,-9:10]
    yy,xx=v+round(float(y0)),u+round(float(x0))
    z=f['m'][yy,xx]
    x,y=(xx-x0)*pixel,(yy-y0)*pixel
    ok=np.hypot(x,y)<.295
    z=z[ok];x=x[ok];y=y[ok]
    z=(z-np.median(z))/(np.max(z)-np.median(z))
    def res(p):
        a,b,wx,wy,amp,c,r,s=p
        mod=amp*np.exp(-.5*(((x-a)/wx)**2+((y-b)/wy)**2))
        return mod+c+r*x+s*y-z
    q=least_squares(res,[0,0,.065,.065,1,0,0,0],bounds=([-.15,-.15,.016,.016,.05,-3,-8,-8],[.15,.15,.2,.2,5,3,8,8]),loss='soft_l1',f_scale=.08)
    a,b,sx,sy=q.x[:4]
    return dict(name=path.name,target=key,fwhm=2.35482*np.sqrt(sx*sy),sx=sx,sy=sy,dx=a,dy=b,rms=np.std(q.fun),bound=int(np.any(q.active_mask)))
if __name__=='__main__':
    out=[]
    for path in sorted(dest.glob('hst*.npz')):
        for key,pt in [('south',sky(.075,.61)),('north',sky(.25,1.12)),('star',targets['star']),('B',targets['B'])]:
            out.append(width(path,key,*pt))
    save('widths.csv',out)
