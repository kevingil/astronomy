from strip226 import *
from scipy.special import expit
from scipy.optimize import nnls
def fitmodel(w,y,sigma,k,mode):
    l=lines[k]
    a,b=[wave(l,z)-wave(l,(zlo+zhi)/2) for z in (zlo,zhi)]
    def predict(p):
        s=p[0]
        def gauss(u):
            return np.exp(-.5*((w-u)/s)**2)
        if mode=='two':
            M=np.stack([gauss(a),gauss(b)])
            amp=np.array([nnls(M.T,z)[0] for z in y])
            return amp@M,amp
        if mode=='smooth':delta=a+(b-a)*expit((p[1]-t)/p[2])
        else:delta=p[1:]
        m=gauss(delta[:,None])
        amp=((m*y).sum(axis=1)/(m*m).sum(axis=1)).clip(min=0)
        return m*amp[:,None],np.stack([amp,delta],axis=1)
    def fn(p):return ((y-predict(p)[0])/sigma[:,None]).ravel()
    if mode=='smooth':
        seeds=[[1.3,t0,.2] for t0 in [.35,.85,1.25,1.7]]
        bound=([.85,-.4,.04],[2.,3.,1.5])
    elif mode=='free':
        seeds=[[1.3,*np.clip(w[y.argmax(axis=1)],a,b)],[1.3,*np.full(len(t),b)],[1.3,*np.full(len(t),a)]]
        bound=([.85]+[a-1.5]*len(t),[2.]+[b+1.5]*len(t))
    else:seeds=[[1.3]];bound=([.85],[2.])
    sol=min((least_squares(fn,q,bounds=bound) for q in seeds),key=lambda f:f.cost)
    return sol,predict(sol.x)
def evaluate():
    d=np.load('spectra.npz')
    scores=[];measure=[]
    for k in lines:
        w=d[k+'v']
        M=np.stack([np.ones_like(w),w],axis=1)
        side=abs(w)>8
        Y=d[k]
        base=Y[:,:,side]@np.linalg.pinv(M[side]).T@M.T
        D=Y-base
        for tag,I,J in [('early',[0,1],[2,3]),('late',[2,3],[0,1])]:
            tr=D[I].mean(axis=0)
            test=D[J].mean(axis=0)
            std=np.std(tr[:,side],axis=1,ddof=2)
            std=std.clip(min=np.median(std)*.6)
            for mode in ['smooth','two','free']:
                sol,(f,amp)=fitmodel(w[~side],tr[:,~side],std,k,mode)
                res=(test[:,~side]-f)/std[:,None]
                gap=(t>=.6)&(t<=2.0)
                scores.append(dict(k=k,train=tag,mode=mode,sigma=sol.x[0],train_mean=np.mean(sol.fun**2),full=np.mean(res**2),gap=np.mean(res[gap]**2),center=sol.x[1] if mode=='smooth' else '',scale=sol.x[2] if mode=='smooth' else '',bound=int(any(sol.active_mask))))
                for x,(q,r),noise,v in zip(t,amp,std,res):
                    measure.append(dict(k=k,train=tag,mode=mode,dist=x,first=q,second=r,noise=noise,mse=np.mean(v*v)))
    return scores,measure
if __name__=='__main__':
    scores,measure=evaluate()
    save('models.csv',scores)
    save('profiles.csv',measure)
