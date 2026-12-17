"""Local registration from the i-band MUSE continuum and independently detected VIS peaks."""
from gas import *
from scipy.ndimage import maximum_filter,gaussian_filter,map_coordinates
from scipy.spatial import cKDTree
from scipy.optimize import least_squares
def run():
    vis,h=uv.fits.getdata(uv.cache/'VIS.fits',header=True)
    w=WCS(h)
    ys,xs=np.mgrid[-21:21.01:.1,-21:21.01:.1]
    u,v=w.all_world2pix(ra-xs/3600/np.cos(np.deg2rad(dec)),dec+ys/3600,0)
    fine=map_coordinates(vis,[v,u],order=1)
    blur=gaussian_filter(fine,3)
    def peaks(m):
        score=m-gaussian_filter(m,12)
        th=mad(score.ravel(),scale='normal')*6
        y,x=np.where((score==maximum_filter(score,17))&(score>th)&(abs(xs)<19)&(abs(ys)<19))
        return [(xs[i,j],ys[i,j]) for i,j in zip(y,x) if np.hypot(xs[i,j],ys[i,j])>2]
    def refine(m,x0,y0):
        use=np.hypot(xs-x0,ys-y0)<.85
        x,y,z=xs[use]-x0,ys[use]-y0,m[use]
        def loss(p):
            dx,dy,s,h,b,t,u=p
            return b+t*x+u*y+h*np.exp(-.5*((x-dx)**2+(y-dy)**2)/s**2)-z
        p=least_squares(loss,[0,0,.32,z.max()-np.median(z),np.median(z),0,0],bounds=([-.32,-.32,.15,0,-np.inf,-np.inf,-np.inf],[.32,.32,.65,np.inf,np.inf,np.inf,np.inf]))
        return np.array([x0,y0])+p.x[:2],p.x[2]
    ref=peaks(blur)
    result=[]
    for j in range(4):
        v0,a0,xy=uv.grid.load(j,6825)
        sel=(v0>6830)&(v0<7040)&(abs(v0-6985)>13)
        m=np.nanmedian(a0[sel],axis=0)
        cx,cy=xy+[2*(int(q['x'])-70)+.25,2*(int(q['y'])-70)-1.35]
        im=map_coordinates(np.nan_to_num(m),[cy+ys/.2,cx+xs/.2],order=1)
        tree=cKDTree(peaks(gaussian_filter(im,.85)))
        for a,b in ref+[(.17,-.32)]:
            target=int(np.hypot(a,b)<1)
            dist,i=tree.query([a,b])
            if not target and dist>.5:continue
            r,s=refine(blur,a,b)
            p,t=refine(im,a,b)
            result.append(dict(block=j,target=target,west=r[0],north=r[1],dx=p[0]-r[0],dy=p[1]-r[1],vis_sig=s,muse_sig=t))
    save('registration.csv',result)
if __name__=='__main__':run()
