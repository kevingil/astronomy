from loaddeep import *
from scipy.signal import correlate
def maps():
    a=np.load('visits.npz')
    meta=read('visits.csv')
    y,x=np.mgrid[-10:11,-10:11]*.1
    X=x-.1*float(meta[0]['x'])
    Y=y-.1*float(meta[0]['y'])
    f=np.array([a[t['oid']]*10**((31.4-float(t['zp']))/2.5) for t in meta],float)
    assert np.all(np.isfinite(f))
    for lim in [.65,.9]:
        for scale in [.08,.13,.2]:
            G=np.exp(-.5*(X**2+Y**2)/scale**2)
            use=np.hypot(X,Y)<lim
            M=np.array([G,X**0,X,Y,X*X,X*Y,Y*Y])[:,use]
            w=G*0
            w[use]=np.linalg.solve(M@M.T,M)[0]*2*np.pi*(scale/.1)**2
            amps=np.stack([correlate(z,w,mode='valid') for z in f])
            yield meta,lim,scale,amps
def stats():
    rows=[]
    y,x=np.mgrid[-28:29,-28:29]*.1
    ring=(np.hypot(x,y)>1)&(np.hypot(x,y)<2.8)
    for meta,lim,scale,A in maps():
        for j,t in enumerate(meta):
            rest=np.delete(A,j,0)
            img=A[j]-np.median(rest,axis=0)
            c=img[28,28]
            score=(c-np.median(img[ring]))/mad(img[ring],scale='normal')
            rows.append(dict(oid=t['oid'],limit=lim,sigma=scale,nJy=A[j,28,28],others=np.median(rest[:,28,28]),difference=c,score=score,above=np.mean(img[ring]>=c)))
    return rows
if __name__=='__main__':
    save('persistent.csv',stats())
