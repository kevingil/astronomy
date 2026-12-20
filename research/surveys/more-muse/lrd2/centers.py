"""Follow-up on all positive fixed trials with an unconstrained local line peak."""
from screen import *
from scipy.optimize import least_squares
from astropy.coordinates import SkyCoord
def centroid(img,ix,iy):
    yy,xx=np.indices(img.shape)
    keep=np.hypot(xx-ix,yy-iy)<3.4
    x,y,d=xx[keep]-ix,yy[keep]-iy,img[keep]
    def model(p):
        a,b,s,h,c=p
        return c+h*np.exp(-.5*((x-a)**2+(y-b)**2)/s**2)
    if not np.isfinite(d).any() or np.nanmax(d)<=0:return None
    fit=least_squares(lambda p:model(p)-np.nan_to_num(d),[0,0,.95,np.nanmax(d),0],bounds=([-2,-2,.55,0,-np.inf],[2,2,3,np.inf,np.inf]))
    dx,dy,width,amp,bg=fit.x
    return ix+dx,iy+dy,width,amp,int(np.any(fit.active_mask[:4]))
def main():
    rows=[]
    for group,filename in [(early,'discover.csv'),(late,'validate.csv')]:
        metadata=read(filename)
        d=np.nan_to_num(sum(make(j,metadata) for j in group)/np.sqrt(len(group)))
        for t in read('tests.csv'):
            if t['sign']!='1':continue
            ix=int(t['j']);iy=int(t['i'])
            p=search.indices(float(t['z']))
            for n in np.argsort([-float(t[k]) for k in search.names])[:3]:
                k=p[n]
                img=d[k]
                result=centroid(img,ix,iy)
                if result is None:continue
                cx,cy,s,h,bound=result
                ra,dec=w.all_pix2world(cx,cy,0)
                dist,j=tree.query([cx,cy])
                r=cat[j]
                rows.append(dict(trial=t['id'],stage=filename[:-4],line=search.names[n],ra=float(ra),dec=float(dec),
                            dx=(cx-ix)*.4,dy=(cy-iy)*.4,sigma_arcsec=s*.4,height=h,boundary=bound,edge=int(min(ix,iy,56-ix,56-iy)<3),
                            sep=dist*.4,product=r['product'],label=r['label']))
    if rows:save('centers.csv',rows)
if __name__=='__main__':main()
