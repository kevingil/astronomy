from maps import *
from fit import sumdata
from scipy.optimize import least_squares
models={'OII':vacuum(np.array([3726.032,3728.815])),'CIII]':np.array([1906.683,1908.734]),'CIV':np.array([1548.204,1550.781]),'MgII':np.array([2796.352,2803.531]),'single':None}
def positions(name,c):
    if name=='single':return np.array([c])
    v=models[name]*vacuum(c)/models[name].mean()
    a=v.copy()
    for _ in range(4):a-=vacuum(a)-v
    return a
def profile(w,name,c,s,r):
    g=np.exp(-.5*((w[:,None]-positions(name,c))/s)**2)
    return g[:,0] if name=='single' else (g[:,0]+r*g[:,1])/(1+r)
def fitone(w,y,name):
    def params(q):
        c,s=q[:2];r=q[2] if len(q)==3 else 0.
        g=profile(w,name,c,s,r)
        X=np.stack((g,np.ones_like(w),w-8001),axis=1)
        a=np.linalg.lstsq(X,y,rcond=None)[0]
        if a[0]<0:a=np.r_[0.,np.linalg.lstsq(X[:,1:],y,rcond=None)[0]]
        return X@a-y,a
    single=name=='single'
    lim=5 if single else 2.5
    low=[8001.1-lim,.85]+([] if single else [.25])
    high=[8001.1+lim,5.5]+([] if single else [4.])
    sols=[least_squares(lambda p:params(p)[0],[8001.1+a,s]+([] if single else [1.]),bounds=(low,high),ftol=1e-7) for a,s in [(0,1.2),(-2,2),(2,2),(0,4)]]
    best=min(sols,key=lambda p:p.cost)
    c,s=best.x[:2]
    z='' if single else vacuum(c)/models[name].mean()-1
    return dict(model=name,center=c,z=z,sep=np.ptp(positions(name,c)),sigma=s,ratio='' if single else best.x[2],rms=np.sqrt(2*best.cost/len(y)),bound=int(any(best.active_mask)))
def run():
    data=np.load('../stamps.npz');rows=[]
    for label,ids in [('early',[0]),('late',[1,2,3,4]),('all',range(5)),('B2',[1]),('B3',[2,3]),('B4',[4])]:
        w,S,_,_=sumdata(data,17,'double',ids)
        for method,y in zip(['plane','raw'],S):
            for tag,q in [('full',np.ones(len(w),bool)),('trim',(w<7990)|(w>7995))]:
                for name in models:
                    rows.append(dict(group=label,method=method,window=tag,n=q.sum(),**fitone(w[q],y[q],name)))
    return rows
if __name__=='__main__':save('lines.csv',run())
