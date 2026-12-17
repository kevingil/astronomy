from q318 import *
from scipy.ndimage import gaussian_filter
r=next(q for q in read('../../ab/muse/ne-tests.csv') if q['id']=='186')
coords={'318':(ras,decs),'186':(float(r['ra']),float(r['dec']))}
def project(d,X,Y,w):
    sig=.35
    mask=(np.hypot(X,Y)<1.4)
    B=np.stack([np.exp(-.5*(np.hypot(X,Y)/sig)**2),X*0+1,X,Y])[:,mask]
    f=d[:,mask]@np.linalg.pinv(B.T)[0]*2*np.pi*(sig/.2)**2
    return f
def free(w,y,mode):
    u=w-7025
    keep=abs(u)<13
    def model(p):
        c,s,h,b,a=p[:5]
        g=np.exp(-.5*((u-c)/s)**2)
        if mode=='OII':
            v=vacuum(c+7025)*vacuum(3728.815)/vacuum(3726.032)
            v=v-(vacuum(v)-v)
            g+=p[-1]*np.exp(-.5*((w-v)/s)**2)
        return (h*g+b+a*u-y)[keep]
    lo=[-7,.9,0,-np.inf,-np.inf];hi=[3.5,4,np.inf,np.inf,np.inf]
    if mode=='OII':lo+=[.35];hi+=[1.55]
    q=min([least_squares(model,[c,1.4,50,0,0]+([.95] if mode=='OII' else []),bounds=(lo,hi)) for c in [-5.,-2.5,0.,1.]],key=lambda p:p.cost)
    c,s,h,b,a=q.x[:5]
    return dict(model=mode,center=round(7025+c,3),sigma=round(s,3),flux=round(s*h*np.sqrt(2*np.pi)*(1+q.x[-1] if mode=='OII' else 1),2),ratio=round(q.x[-1],3) if mode=='OII' else '',rms=round(np.sqrt(np.mean(q.fun**2)),3),bound=int(any(q.active_mask)))
def measure():
    spec={k:[] for k in coords}; sp=[];fitspec=[]
    for j in range(4):
        w,a,p=load(j,6825)
        ok=abs(w-7025)<22
        w=w[ok];a=a[ok]
        weights=specweights(w,np.array([7025.]),1.55)
        image=np.tensordot(weights,a,1)
        for k,(ra,dec) in coords.items():
            u,v=p+pos(ra,dec)/.2
            y,x=np.mgrid[-10:11,-10:11]
            i,l=np.rint([u,v]).astype(int)
            X,Y=(x+i-u)*.2,(y+l-v)*.2
            d=a[:,y+l,x+i].astype(float)
            f=project(d,X,Y,w)
            spec[k].append((w,f))
            mask=np.hypot(X,Y)<1.5
            U,V=X[mask],Y[mask];data=image[y+l,x+i][mask]
            def model(p):
                b,c,s,h,a,q,r=p
                return h*np.exp(-.5*((U-b)**2+(V-c)**2)/s**2)+a+q*U+r*V-data
            q=least_squares(model,[0,0,.35,20,0,0,0],bounds=([-.95,-.95,.15,0,-np.inf,-np.inf,-np.inf],[.95,.95,.92,np.inf,np.inf,np.inf,np.inf]))
            b,c,s,h=q.x[:4]
            sp.append(dict(id=k,j=j,west=b,north=c,fwhm=s*2.355,contrast=h/mad(q.fun,scale='normal'),bound=int(any(q.active_mask))))
    for k,S in spec.items():
        for label,J in [('early',[0,1]),('late',[2,3]),('all',range(4))]+[(str(j),[j]) for j in range(4)]:
            w,f=np.mean([S[j] for j in J],axis=0)
            for mode in ['single','OII']:fitspec.append(dict(id=k,group=label,**free(w,f,mode)))
    return sp,fitspec
if __name__=='__main__':
    print(np.linalg.norm(pos(*coords['318'])-pos(*coords['186'])))
    s,f=measure()
    save('q318-spatial.csv',s);save('q318-fit.csv',f)
