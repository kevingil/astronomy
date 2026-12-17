from extract import *
from scipy.interpolate import CubicSpline
def get(d,i,k,j,typ='fixed'):
    pre=f'{i}-{j}-{k}-'
    w,s,p=d[pre+'spectra']
    x,y,n,high,low=d[pre+'meta']
    Y,X=np.mgrid[-8:9,-8:9]
    z=map_coordinates(d[pre+typ],[Y+10-y,X+10-x],order=1)
    return w,s,p,z
def sumdata(d,i,k,J,typ='fixed'):
    data=[get(d,i,k,j,typ) for j in J]
    p=predict(k,200 if i in [9,10] else 0)
    h=p.mean()
    w=data[0][0]
    w=w[(abs(w-h)<16.)&(w>max(a[0][0] for a in data))&(w<min(a[0][-1] for a in data))]
    A=np.mean([CubicSpline(u,np.stack([s,r]),axis=1)(w) for u,s,r,z in data],axis=0)
    return w,A,np.nanmean([a[3] for a in data],axis=0),p
def spatial(img):
    y,x=np.mgrid[-8:9,-8:9]*.2
    sel=np.isfinite(img)&(np.hypot(x,y)<1.4)
    u,v,d=x[sel],y[sel],img[sel].astype(float)
    def residual(p):
        a,b,h,s,g,l,m=p
        return h*np.exp(-.5*((u-a)**2+(v-b)**2)/s**2)+g+l*u+m*v-d
    q=least_squares(residual,[0,0,np.ptp(d),.38,np.median(d),0,0],bounds=([-.9,-.9,0,.145,-np.inf,-np.inf,-np.inf],[.9,.9,np.inf,1.,np.inf,np.inf,np.inf]))
    a,b,h,s=q.x[:4]
    return dict(west=a,north=b,fwhm=s*2.355,amp=h,height=h/mad(q.fun,scale='normal'),bound=int(any(q.active_mask)))
def spectral(w,s,lams):
    use=abs(w-lams.mean())<13.5
    u=w[use]-lams.mean()
    d=s[use]
    def profiles(delta,sig):
        return np.exp(-.5*((w[use]-lams[:,None]-delta)/sig)**2)/(sig*np.sqrt(2*np.pi))
    m=np.vstack([profiles(0,1.35),u*0+1,u])
    f=np.linalg.pinv(m.T)@d
    fixed=f[:-2].sum()
    scatter=mad(d-f@m,scale='normal')*np.linalg.norm(np.linalg.pinv(m.T)[:-2].sum(0))
    def fn(p):return p[2:-2]@profiles(*p[:2])+p[-2]+p[-1]*u-d
    seed=np.r_[0,1.35,np.maximum(f[:-2],1.),f[-2:]]
    q=least_squares(fn,seed,bounds=([-3,.8]+[0]*len(lams)+[-np.inf,-np.inf],[3,3.5]+[np.inf]*(len(lams)+2)))
    return dict(fixed=fixed,noise=scatter,free=q.x[2:-2].sum(),delta=q.x[0],width=q.x[1],first=f[0],last=f[-3],bound=int(any(q.active_mask)))
def analyze():
    d=np.load('stamps.npz')
    spat=[];spec=[]
    for i in (0,4,9,10,17):
        ks=['O3','weak','Hb','O2'] if i in (0,4) else ['double','Ne'] if i==17 else ['double']
        for k in ks:
            for group,J in [('early',[0]),('late',[1,2,3,4]),('all',range(5))]:
                w,A,z,p=sumdata(d,i,k,J)
                spat.append(dict(id=i,k=k,group=group,part='fixed',**spatial(z)))
                if len(p)>1:
                    for part in ('first','last'):
                        img=sumdata(d,i,k,J,part)[2]
                        spat.append(dict(id=i,k=k,group=group,part=part,**spatial(img)))
                for a,b in zip(['plane','raw'],A):
                    spec.append(dict(id=i,k=k,group=group,kind=a,**spectral(w,b,p)))
    return spec,spat
if __name__=='__main__':
    sp,im=analyze()
    save('spectral.csv',sp);save('centroids.csv',im)
    for t in sp:
        if t['kind']=='plane' and (t['group']=='all' or t['id']==4):print(t['id'],t['k'],t['group'],*[round(t[k],2) for k in ['fixed','noise','delta','width']],t['bound'])
