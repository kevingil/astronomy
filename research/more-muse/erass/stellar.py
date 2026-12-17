"""Exploratory template comparison for the cataloged close pair."""
from resident import *
from scipy.ndimage import median_filter,maximum_filter1d
def air(l):
    q=(1.e4/l)**2
    return l/(1+1.e-8*(8342.13+2406030/(130-q)+15997/(38.9-q)))
def compare():
    t=read('template.csv')[0]
    path=dest/'sdss023.fit'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==t['sha']
    sp,h=fits.getdata(path,header=True)
    rest=10**(h['COEFF0']+np.arange(sp.shape[1])*h['COEFF1'])
    model=gaussian_filter1d(sp[0],1)-gaussian_filter1d(sp[0],23)
    cats=['south','north','wide_south','wide_north']
    dt=np.genfromtxt('spectra.csv',delimiter=',',names=True)
    z=np.arange(100,6501)*.0002
    rows=[]
    vec=[]
    for j in range(6):
        f=dt[dt['j']==j]
        wave=f['wave']
        signals=[]
        for name in cats:
            x=f[name]
            use=np.isfinite(x)&(wave>4840)&(wave<9240)
            for a,b in [(5730,6080),(6860,6940),(7160,7350),(7570,7720),(8090,8370),(8920,9250)]:
                use&=~((wave>=a)&(wave<=b))
            y=np.interp(wave,wave[use],x[use])
            diff=y-gaussian_filter1d(y,25)
            noise=1.4826*median_filter(abs(diff),121)
            noise=np.maximum(noise,.5*np.median(noise[use]))
            w=use/noise
            signals.append((w,np.clip(diff*w,-5,5)))
        vac=wave*wave/air(wave)
        scores=[]
        for zs in np.array_split(z,60):
            m=np.interp(vac/(1+zs[:,None]),rest,model,left=0,right=0)
            scores.append(np.array([np.sum(m*w*s,axis=1)/np.linalg.norm(m*w,axis=1) for w,s in signals]))
        vec.append(np.hstack(scores))
    for name,t in zip(cats,np.array(vec).transpose(1,0,2)):
        a=t[:3].sum(axis=0)/np.sqrt(3)
        b=t[3:].sum(axis=0)/np.sqrt(3)
        for sign in [1,-1]:
            loc=np.where(maximum_filter1d(sign*a,51)==sign*a)[0]
            for rank,i in enumerate(loc[np.argsort(-sign*a[loc])][:10]):
                rows.append(dict(target=name,sign=sign,rank=rank,z=z[i],early=a[i],late=b[i],scores=' '.join('%.2f'%s for s in t[:,i])))
        k=np.argmax(a+b)
        print(name,'best combined',z[k],a[k],b[k])
    save('stellar.csv',rows)
if __name__=='__main__':compare()
