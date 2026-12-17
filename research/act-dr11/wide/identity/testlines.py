from maps import *
def air(a):
    b=a
    for _ in range(4):b=b+a-vacuum(b)
    return b
z=1.14654
pred={'OIIa':3726.032,'OIIb':3728.815,'NeIII':3868.76,'NeV':3425.86,'H9':3835.39,'H8':3889.05,'NeIIIb':3967.47,'Heps':3970.07,'Hdelta':4101.74,'Hgamma':4340.47}
def lines():
    for k,w in pred.items():yield k,air(vacuum(w)*(1+z))
    for k,w in [('CII]',2326.11),('MgIIa',2796.352),('MgIIb',2803.531)]:yield k,air(w*(1+z))
def measure():
    t=read('inputs.csv')
    data=np.load('spectra.npz')
    stamps=[]
    for i,r in enumerate(t):
        wave=float(r['start'])+np.arange(int(r['count']))*float(r['step'])
        stamps.append((wave,data[str(i)]))
    rows=[]
    for k,lam in lines():
        offsets=np.arange(-80,81)*1.25
        cen=lam+offsets
        flux=[]
        for wave,d in stamps:
            dx=wave[None,:]-cen[:,None]
            ok=(abs(dx)<13.5)&np.isfinite(d[0])
            g=np.exp(-.5*(dx/1.25)**2)/(1.25*np.sqrt(2*np.pi))
            X=np.stack([g,dx*0+1,dx],axis=2)*ok[:,:,None]
            w=np.linalg.pinv(np.swapaxes(X,1,2)@X)[:,0,:]
            f=(w[:,None,:]*X).sum(2)@np.nan_to_num(d.T)
            f[(ok.sum(1)<19)|((ok&(abs(dx)<2.5)).sum(1)<3)]=np.nan
            flux.append(f)
        for group,idx in [('early',[0]),('late',[1,2,3,4]),('all',range(5))]:
            for method,j in [('plane',0),('curve',1)]:
                m=np.mean([flux[i][:,j] for i in idx],axis=0)
                test=(abs(offsets)>=15)&np.isfinite(m)
                if not np.isfinite(m[80]) or test.sum()<45:continue
                v=m[test];s=mad(v,scale='normal')
                rows.append(dict(line=k,lam=round(lam,3),group=group,method=method,flux=round(m[80],2),scatter=round(s,2),score=round((m[80]-np.median(v))/s,2),above=int(sum(v>=m[80])),n=len(v)))
    return rows
if __name__=='__main__':
    table=measure()
    save('secondary.csv',table)
    for k,w in lines():
        print(k,round(w,2),[t['score'] for t in table if t['line']==k])
