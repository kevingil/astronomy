from loaddeep import *

def measurements(d):
    rows=[]
    scores=[]
    for k in sets:
        v=d[k+'flux']
        var=d[k+'error']
        sig=mad(v[1:],scale='normal')
        med=np.median(v[1:])
        z=(v-med)/sig
        scores.append(z)
        rows.append(dict(line=k,wave=targets[k].mean(),flux=v[0],stat=var[0],noise=sig,median=med,score=z[0],higher=sum(z[1:]>=z[0]),n=len(v)-1))
    s=np.clip(scores[1:],-5,5).sum(axis=0)
    return rows,(s[0],sum(s[1:]>=s[0]))

def testbridge():
    d=np.load('../field.npz')
    y,x=np.mgrid[-22:23,-14:58]*.2
    samples=[]
    for name in ['early','late']:
        for band,img in zip(['narrow','broad'],d[name]):
            for u,v in [(6.4,-1.8),(7.8,.2),(5.2,1.8)]:
                t=(x*u+y*v)/np.hypot(u,v)
                l=(y*u-x*v)/np.hypot(u,v)
                a,b,c=[np.mean(img[(t>=1.6)&(t<=3.6)&(abs(l-off)<.5)],dtype=float) for off in [0,-1.6,1.6]]
                samples.append(dict(group=name,band=band,west=u,north=v,ridge=a,low=b,high=c,diff=a-(b+c)/2))
    return samples

def psf(d):
    a=read('alignment.csv')[0]
    assert a['id']=='0'
    x,y=[float(a[k])+float(a['d'+k]) for k in 'xy']
    im=d['cont']
    yy,xx=np.indices(im.shape)
    use=np.hypot(xx-x,yy-y)<10
    X,Y=(xx[use]-x)*.2,(yy[use]-y)*.2
    data=im[use]
    def fn(t):
        u,v,f,b,A,k,m,n=t
        scale=f/(2*np.sqrt(2**(1/b)-1))
        return k+X*m+Y*n+A*(1+((X-u)**2+(Y-v)**2)/scale**2)**(-b)-data
    q=least_squares(fn,[0,0,.85,3,100,0,0,0],bounds=([-.4,-.4,.4,1.15,0,-np.inf,-np.inf,-np.inf],[.4,.4,1.4,12,np.inf,np.inf,np.inf,np.inf]))
    return q.x[2:4]

def profiles(d):
    u,v=d['center']-np.rint(d['center'])
    y,x=np.mgrid[-30:31,-25:61]
    X,Y=.2*(x-u),.2*(y-v)
    w=d['O3wave']
    a=d['around'].astype(float)
    sel=(w>7056.8)&(w<7062.1)
    img=1.25*(a[sel]-np.nanmedian(a[(abs(w-7057)>12)&(abs(w-7057)<21)],axis=0)).sum(0)
    src=(X>=3.5)&(X<=11.4)&(abs(Y)<=5)
    test=np.hypot(X,Y)<1.4
    g=np.exp(-.5*((X[test]**2+Y[test]**2)/.35**2))
    M=np.array([g,g*0+1,X[test],Y[test]])
    W=np.linalg.solve(M@M.T,M)[0]*2*np.pi*(.35/.2)**2
    # Treat every positive pixel as additional intrinsic flux in the neighboring region.
    # Smooth it again. This is a stress test, not PSF deconvolution.
    r2=(X[test,None]-X[src][None,:])**2+(Y[test,None]-Y[src][None,:])**2
    pos=img[src].clip(min=0)
    samples=[]
    for tag,(f,b) in [('reference',psf(d)),('wide',(1.,1.8)),('extreme',(1.2,1.4))]:
        s2=f*f/(4*(2**(1/b)-1))
        wings=(1+r2/s2)**(-b)*.04*(b-1)/(np.pi*s2)@pos
        samples.append(dict(model=tag,fwhm=f,beta=b,neighbor=pos.sum(),raw=img[test]@W,leak=wings@W,mean=wings.mean(),peak=wings.max()))
    return samples
if __name__=='__main__':
    d=np.load('reduction.npz')
    r,j=measurements(d)
    print(j)
    for k,l in [('scores',r),('bridge',testbridge()),('wings',profiles(d))]:
        save(k+'.csv',l)
