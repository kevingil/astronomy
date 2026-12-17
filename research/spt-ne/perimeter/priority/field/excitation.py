"""Compare the standard [N II] excitation ratios across spatial and wavelength fits."""
from archives import *
from grid import np,load,center,bands
from scipy.stats import median_abs_deviation
def ratios(t):
    x=np.log10(t['NII']/t['Ha'])
    y=np.log10(t['OIII']/t['Hb'])
    return dict(log_n2=x,log_o3=y,balmer=t['Ha']/t['Hb'],kauffmann=.61/(x-.05)+1.3-y,kewley=.61/(x-.47)+1.19-y)
def measure(j):
    out=[]
    fitted={}
    for line,r0,sigma in [('Hb',4861.33,1.45),('OIII',5006.84,1.43),('Ha',6562.8,1.75),('NII',6583.45,1.75)]:
        lam=1.32047*r0
        b=min(bands,key=lambda b:abs(b+112.5-lam))
        wave,d,xy=load(j,b)
        x0,y0=xy-np.array(offset(*center))/.2
        y,x=np.mgrid[-12:13,-12:13]
        y=y.ravel()+int(round(y0))
        x=x.ravel()+int(round(x0))
        w,n=(x-x0)*.2,(y-y0)*.2
        radius=np.hypot(w,n)
        sky=(radius>1.55)&(radius<2.2)
        for window in [9,12]:
            k=abs(wave-lam)<window
            v=wave[k]-lam
            assert v.min()<-7 and v.max()>7
            kernel=np.exp(-.5*(v/sigma)**2)/(sigma*np.sqrt(2*np.pi))
            weights=np.linalg.pinv(np.stack([kernel,v**0,v],axis=1))[0]
            idx=np.where(k)[0][:,None]
            for ap in [.6,1.2]:
                inside=radius<ap
                def estimate(dx,dy):
                    if x.min()+dx<0 or x.max()+dx>=d.shape[2] or y.min()+dy<0 or y.max()+dy>=d.shape[1]:return None
                    z=d[idx,y+dy,x+dx].astype(float)
                    if not np.all(np.isfinite(z[:,sky|inside])):return None
                    g=z[:,inside].sum(axis=1)-inside.sum()*np.median(z[:,sky],axis=1)
                    return weights@g
                a=estimate(0,0)
                assert a is not None
                key=(ap,window)
                fitted.setdefault(key,dict())[line]=a
                controls=[]
                for dist in [4,6,8,10]:
                    for direction in range(16):
                        theta=direction*np.pi/8
                        dx,dy=np.rint(dist*5*np.array([np.cos(theta),np.sin(theta)])).astype(int)
                        val=estimate(dx,dy)
                        if val is not None:controls.append(val)
                out.append(dict(j=j,line=line,ap=ap,window=window,flux=a,sigma=sigma,n=len(controls),median=np.median(controls),scatter=median_abs_deviation(controls,scale='normal'),exceed=sum(abs(np.array(controls))>=abs(a))))
    derived=[]
    for (ap,window),values in fitted.items():
        derived.append(dict(j=j,ap=ap,window=window,**values,**ratios(values)))
    for ap in [.6,1.2]:
        values={r['line']:float(r['flux']) for r in read('../../native.csv') if int(r['j'])==j and float(r['ap'])==ap and r['line'] in fitted[(ap,9)]}
        derived.append(dict(j=j,ap=ap,window='free',**values,**ratios(values)))
    return derived,out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(2) as pool:results=list(pool.map(measure,range(4)))
    save('ratios.csv',[t for d,_ in results for t in d])
    save('excitation.csv',[t for _,c in results for t in c])
