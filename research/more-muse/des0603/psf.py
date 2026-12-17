from linefit import *
from scipy.optimize import least_squares
xs,ys=(a-90.98346085)*3600*c,(-35.965168-b)*3600
def fitimage(x,y,m,x0,y0,radius,kind):
    r=np.hypot(x-x0,y-y0)
    q=r<radius
    u=x[q]-x0;v=y[q]-y0
    h=m[q]; h=(h-np.median(h))/(np.max(h)-np.median(h))
    def res(p):
        dx,dy,s1,s2,phi,amp,b,t1,t2=p
        a=(u-dx)*np.cos(phi)+(v-dy)*np.sin(phi)
        b1=-(u-dx)*np.sin(phi)+(v-dy)*np.cos(phi)
        dist=(a/s1)**2+(b1/s2)**2
        prof=np.exp(-dist*.5) if kind=='gauss' else (1+dist*(2**.4-1)/1.38629436)**(-2.5)
        return amp*prof+b+t1*u+t2*v-h
    t=least_squares(res,[0,0,.35,.32,.4,1,0,0,0],bounds=([-.4,-.4,.1,.1,-5,0,-2,-2,-2],[.4,.4,1.4,1.4,5,3,2,2,2]),loss='soft_l1',f_scale=.09)
    dx,dy,u1,v1,th=t.x[:5]
    if u1<v1:u1,v1,th=v1,u1,th+np.pi/2
    return dict(dx=dx,dy=dy,major=2.35482*u1,minor=2.35482*v1,pa=(np.degrees(th)-90)%180,fwhm=2.35482*np.sqrt(u1*v1),rms=np.std(t.fun),bound=int(np.any(t.active_mask)))
def go():
    rows=[]
    for j in range(4):
        f=np.load(dest/f'ties-{j}.npz');m=f['m']
        yy,xx=np.indices(m.shape)
        u,v=(xx-f['x'])*.2,(yy-f['y'])*.2
        l,x,y,d=load(j,7488)
        mask=abs(l-7488.33)
        img=(np.exp(-.5*(mask/1.4)**2)@(d-np.nanmedian(d[(mask>14)&(mask<38)],axis=0)).reshape(len(l),-1)).reshape(x.shape)
        for radius in [1.,1.5]:
            for kind in ['gauss','moffat']:
                for label,args in [('star',(u,v,m,xs,ys)),('oxygen',(x,y,img,0,0))]:
                    r=fitimage(*args,radius,kind)
                    rows.append(dict(j=j,radius=radius,kind=kind,target=label,**r))
    save('psf.csv',rows)
if __name__=='__main__':go()
