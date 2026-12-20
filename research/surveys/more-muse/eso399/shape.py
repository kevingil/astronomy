"""Follow-up on the northern Hα knot against two broad-wing PSF estimates."""
from testcore import *
from scipy.optimize import least_squares
ax,ay=.55,1.60
def broad(j):
    f=np.load(dest/f'central-{j}-6660.npz')
    v,d=f['v'],f['a']
    ref=((v<6669)|((v>6800)&(v<6825)))
    b,a=np.polyfit(v[ref]-6730,d[ref].reshape(ref.sum(),-1),1).reshape(2,*X.shape)
    sub=d-a-b*(v[:,None,None]-6730)
    return {name:sub[(v>l)&(v<r)].mean(axis=0) for name,l,r in [('blue',6686,6699),('red',6764,6778)]}
def fit(img,a,b,r,deg):
    sel=np.hypot(X-a,Y-b)<=r
    x,y=X[sel]-a,Y[sel]-b
    z=img[sel]
    z=z/np.ptp(z)
    def model(p):
        u,v,w,h,rho=p
        s,t=(x-u)/w,(y-v)/h
        g=np.exp(-.5*(s*s+t*t-2*rho*s*t)/(1-rho*rho))
        A=np.stack([g,x**0,x,y]+([x**2,x*y,y**2] if deg==2 else []),axis=1)
        vals=np.linalg.lstsq(A,z,rcond=None)[0]
        return A@vals-z,vals[0]
    t=least_squares(lambda p:model(p)[0],[0,0,.08,.08,0],bounds=([-.12,-.12,.025,.025,-.8],[.12,.12,.22,.22,.8]))
    u,v,w,h,rho=t.x
    Q=np.array([[w*w,w*h*rho],[w*h*rho,h*h]])
    val,vec=np.linalg.eigh(Q)
    minor,major=2.355*np.sqrt(val)
    err,height=model(t.x)
    return dict(r=r,degree=deg,x=a+u,y=b+v,major=major,minor=minor,pa=np.rad2deg(np.arctan2(-vec[0,1],vec[1,1]))%180,amplitude=height/np.std(err),xx=Q[0,0],xy=Q[0,1],yy=Q[1,1])
def lineimage(t,name):
    dx,d=t[name]
    v=dx*299792.458/(lines[name]*(1+Z))
    return d[abs(v-190)<110].sum(axis=0)
def measure():
    rows=[]
    for j in narrow:
        t=stack([j])
        m=broad(j)
        for name in ['Hα','[N II]']:m[name]=lineimage(t,name)
        for name,img in m.items():
            a,b=(0,0) if name in ('blue','red') else (ax,ay)
            for r in [.25,.35,.45]:
                for deg in [1,2]:
                    rows.append(dict(j=j,line=name,**fit(img,a,b,r,deg)))
    save('shape.csv',rows)
if __name__=='__main__':measure()
