from detectors import *
from scipy.ndimage import gaussian_filter
def pilot(h):
    f,w,m=raw(h);f=np.nan_to_num(f).clip(-100,100)
    def pix(table):
        z=np.array([[float(t['ra']),float(t['dec'])] for t in table])
        return w.all_world2pix(z,0).T
    tab=[t for t in read('stars.csv') if t['flux'] and float(t['flux'])>100]
    x,y=pix(tab)
    valid=(x>100)&(x<1940)&(y>120)&(y<1920)
    print(h['oid'],h['angle'],h['tilt'],'nstar',sum(valid),flush=True)
    # Compare a stack at bright continuum positions against line catalog predictions.
    x,y=np.rint([x[valid],y[valid]]).astype(int)
    if len(x)<4:return []
    yy,xx=np.mgrid[-110:111,-700:701]
    def stack(x,y,zz):
        a=np.zeros(xx.shape);b=a.copy()
        for u,v in zip(x,y):
            X,Y=xx+u,yy+v
            keep=(X>1)&(X<2038)&(Y>1)&(Y<2038)
            a[keep]+=zz[Y[keep],X[keep]]
            b+=keep
        return a/np.maximum(b,1)
    out=[]
    def report(typ,a,n,sign):
        peak=(a==maximum_filter(a,(9,35)))&(abs(xx)<610)&(abs(yy)<90)
        good=a[(abs(xx)<600)&(abs(yy)<85)]
        s=mad(good,scale='normal');c=np.median(good)
        p=np.flatnonzero(peak);p=p[np.argsort(a.ravel()[p])[-4:][::-1]]
        rows=[]
        for i in p:
            rows.append(dict(oid=h['oid'],kind=typ,sign=sign,n=n,x=xx.ravel()[i],y=yy.ravel()[i],contrast=round((a.ravel()[i]-c)/s,2),sha=m['sha']))
        print(h['oid'],typ,sign,[(int(r['x']),int(r['y']),float(r['contrast'])) for r in rows[:2]],flush=True)
        return rows
    a=stack(x,y,f)
    out+=report('continuum',gaussian_filter(a,[1.6,14])-gaussian_filter(a,[8,14]),len(x),0)
    f=gaussian_filter(f,1.35)-gaussian_filter(f,[1.35,7])
    table=[t for t in read('emit-deep.csv') if t['flag']=='0' and float(t['flux'])>0 and 12500<float(t['wave'])<18500]
    x,y=pix(table);lam=np.array([float(t['wave']) for t in table])
    ok=(x>150)&(x<1890)&(y>120)&(y<1920)
    print(h['oid'],'nline',ok.sum(),flush=True)
    if ok.sum()>4:
        for sign in [1,-1]:
            X=np.rint(x[ok]+sign*(lam[ok]-15500)/13.4).astype(int)
            Y=np.rint(y[ok]).astype(int)
            a=stack(X,Y,f)
            out+=report('catalog',a,ok.sum(),sign)
    return out
if __name__=='__main__':
    jobs=[read('headers.csv')[i] for i in [0,1,2,3]]
    with ThreadPoolExecutor(2) as pool:
        save('pilot.csv',sum(pool.map(pilot,jobs),[]))
