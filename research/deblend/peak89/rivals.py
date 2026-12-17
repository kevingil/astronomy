"""Contrast with alternative stellar redshifts in the six diagnostic intervals."""
from spatial import *
def evaluate():
    A,noise=weights()
    data,h=fits.getdata(cache/'sdss-0.fits',header=True)
    l=10**(h['COEFF0']+h['COEFF1']*np.arange(data.shape[1]))/1.00028
    d=np.load(cache/'local89.npz')['d'][:,:,0]
    d=np.array([d[:2].mean(axis=0),d[2:].mean(axis=0),d.mean(axis=0)])
    z=np.arange(1500,3001)*.0002
    dots=[]
    norms=[]
    for a in A:
        sel=a!=0
        w=wave[sel]
        x=(w-w.mean())/np.ptp(w)
        s=1/noise[sel]
        t=np.interp(w/(1+z[:,None]),l,data[0])
        t/=np.median(t,axis=1)[:,None]
        q=np.array([t[np.argmin(abs(z-g))] for g in [.4256,.4294]])
        B=np.array([*q,x**0,x,x*x,x**3,x**4])
        Q=np.linalg.qr((B*s).T)[0]
        T=t*s
        T-=(T@Q)@Q.T
        T[w.min()/(1+z)<l.min()]=0  # drop the interval if outside the template
        dots.append((d[:,:,sel]*s)@T.T)
        norms.append(np.sum(T**2,axis=1))
    dots=np.array(dots)
    norms=np.array(norms)
    records=[]
    export=[]
    for tag,idx in [('all',[0,1,2,3,4,5]),('Ca',[1]),('blue',[0,1]),('red',[2,3,4,5]),('noCa',[0,2,3,4,5])]:
        # At fitted nuisance velocities, the corresponding basis vanishes.
        score=dots[idx].sum(axis=0)/np.sqrt(np.maximum(1e-14,norms[idx].sum(axis=0)))
        valid=norms[idx].sum(axis=0)>1.e-14
        q=score[:,:,valid]
        score=(score-np.median(q,axis=-1,keepdims=True))/mad(q,axis=-1,scale="normal",keepdims=True)
        score[:,:,~valid]=-np.inf
        for stage,tests in zip(['first','later','both'],score):
            for mode,y in enumerate(tests):
                best=y.argmax()
                near=np.argmax(np.where(abs(z-.4314)<.002,y,-np.inf))
                other=np.argmax(np.where(abs(z-.4314)>.003,y,-np.inf))
                records.append(dict(stage=stage,mode=mode,band=tag,z=round(z[best],5),contrast=y[best],local_z=round(z[near],5),local_contrast=y[near],alternative=round(z[other],5),alt_contrast=y[other],fixed=y[np.argmin(abs(z-.4314))]))
        if tag=='all':
            export=[dict(z=round(u,5),early=v,later=w,both=x) for u,v,w,x in zip(z,*score[:,0])]
    save('rivals.csv',records)
    save('scan.csv',export)
if __name__=='__main__':evaluate()
