from frame import *
from scipy.signal import fftconvolve
from scipy.optimize import least_squares
def sources(im,s,minscore=5):
    q=gaussian_filter(im,s)-gaussian_filter(im,s*4)
    sigma=mad(q,axis=None,scale='normal')
    y,x=np.where((maximum_filter(q,2*round(s)+3)==q)&(q>minscore*sigma))
    ids=np.argsort(-q[y,x])
    return np.c_[x[ids],y[ids],q[y[ids],x[ids]]/sigma]
def centroid(im,x,y):
    i,j=int(round(x)),int(round(y))
    Y,X=np.mgrid[-5:6,-5:6]
    d=im[Y+j,X+i]
    def err(q):
        dx,dy,a,s,b,g,h=q
        return (a*np.exp(-.5*((X-dx)**2+(Y-dy)**2)/s**2)+b+g*X+h*Y-d).ravel()
    p=least_squares(err,[0,0,np.ptp(d),2.1,np.median(d),0,0]).x
    return p+[i,j,0,0,0,0,0]
def ref(j):
    w,f,c,m=get(j,6900,24)
    good=np.all(np.isfinite(f),axis=0)
    valid=distance_transform_edt(np.pad(good,1))[1:-1,1:-1]>10
    im=np.where(good,np.mean(f,axis=0),0.)
    y,x=np.indices(im.shape)
    a,b=c.all_pix2world(x,y,0)
    u,v=wcs.all_world2pix(a,b,0)
    vis=map_coordinates(smooth,[v,u],order=1)
    def high(im):
        d=im-gaussian_filter(im,6)
        return np.arcsinh(d/max(1e-8,mad(d[valid],scale='normal')))
    corr=fftconvolve(high(gaussian_filter(im,1.2))*valid,high(vis)[::-1,::-1],mode='full')
    dy,dx=np.array(np.unravel_index(corr.argmax(),corr.shape))-np.array(im.shape)+1
    assert np.hypot(dx,dy)<(55 if j==2 else 18),(dx,dy)
    stars=[]
    for i,l,s in sources(vis,1.2,5)[:120]:
        if min(i,l,377-i,377-l,i+dx,l+dy,377-i-dx,377-l-dy)<7 or not valid[int(l+dy),int(i+dx)]:continue
        p=centroid(im,i+dx,l+dy)
        q=centroid(vis,i,l)
        err=np.linalg.norm(p[:2]-q[:2]-[dx,dy])
        if err<1.75 and 1.1<p[3]<4.8 and 1.1<q[3]<4.8 and p[2]>0 and q[2]>0:
            stars.append(dict(j=j,x=q[0],y=q[1],dx=p[0]-q[0],dy=p[1]-q[1],muse=p[3],vis=q[3]))
    V=np.array([[a['dx'],a['dy']] for a in stars])
    mask=np.linalg.norm(V-np.median(V,axis=0),axis=1)<.85
    shift=np.median(V[mask],axis=0)
    for a,g in zip(stars,mask):a['keep']=int(g)
    m.update(rough_x=dx,rough_y=dy,sx=shift[0],sy=shift[1],n=mask.sum(),scatter=np.median(np.linalg.norm(V[mask]-shift,axis=1)))
    print(j,dx,dy,shift,mask.sum(),m['scatter'],flush=True)
    assert mask.sum()>=5
    save('shift'+str(j)+'.csv',[m]);save('points'+str(j)+'.csv',stars)
    return m,stars
if __name__=='__main__':
    im,wcs,meta=getvis()
    save('vis.csv',[meta])
    smooth=gaussian_filter(im,3)
    positions=sources(im,1.25,6)
    ra1,dec1=wcs.all_pix2world(*positions[:,:2].T,0)
    rows=[dict(i=i,x=int(x),y=int(y),ra=round(a,8),dec=round(b,8),snr=round(s,2)) for i,((x,y,s),a,b) in enumerate(zip(positions,ra1,dec1)) if 25<x<842 and 25<y<842]
    print(len(rows),flush=True)
    save('peaks.csv',rows)
    with ThreadPoolExecutor(3) as pool:ans=list(pool.map(ref,range(5)))
    save('reg.csv',[m for m,q in ans])
    save('matches.csv',sum([q for m,q in ans],[]))
