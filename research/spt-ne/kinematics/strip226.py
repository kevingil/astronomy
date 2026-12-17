from line226 import *
axis=project(62.81377552,-48.31675134)
axis/=np.linalg.norm(axis)
t=np.arange(14)/5
def extract(job):
    j,k=job
    lam=wave(lines[k],(zlo+zhi)/2)
    x,y,w,d=sample(j,lam)
    r=np.hypot(x-axis[0]*t[:,None,None],y-axis[1]*t[:,None,None])
    wt=np.exp(-.5*(r/.22)**2)*(r<.65)
    wt/=wt.sum((1,2),keepdims=True)
    return w-lam,wt.reshape(len(t),-1)@d.reshape(len(w),-1).T
def build():
    jobs=[(j,k) for j in range(4) for k in lines]
    with ThreadPoolExecutor(2) as pool:res=dict(zip(jobs,pool.map(extract,jobs)))
    data={}
    for k in lines:
        from scipy.interpolate import CubicSpline
        w=res[0,k][0]
        w=w[abs(w)<16.7]
        print(k,[r[0][0] for r in [res[j,k] for j in range(4)]])
        a=np.stack([CubicSpline(*res[j,k],axis=1,extrapolate=False)(w) for j in range(4)])
        assert np.isfinite(a).all()
        data[k+'v']=w
        data[k]=a
    np.savez_compressed('spectra.npz',**data)
if __name__=='__main__':build()
