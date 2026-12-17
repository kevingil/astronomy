from companions import *
from astropy.cosmology import Planck18
def test():
    d=np.load('compact.npz')
    out=[]
    for group,N in [('first',[0,1]),('last',[2,3]),('both',range(4))]:
        w,v=[np.mean([d[f'{j}-O3-{k}'].astype(float) for j in N],0) for k in ['w','spec']]
        u=w-7059.368
        sel=abs(u)<13
        for mode in ['single','O2']:
            def residual(p):
                mu,s,g,a,b=p[:5]
                f=np.exp(-.5*((u-mu)/s)**2)
                if mode=='O2':
                    l=vacuum(mu+7059.368)*vacuum(3728.815)/vacuum(3726.032)
                    shift=l-(vacuum(l)-l)-7059.368
                    f+=p[5]*np.exp(-.5*((u-shift)/s)**2)
                return (v-a-b*u-g*f)[sel]
            low=[-8,.95,0,-np.inf,-np.inf];high=[3,4,np.inf,np.inf,np.inf]
            if mode=='O2':low+=[.35];high+=[1.55]
            seeds=[[0,1.3,110,0,0]] if mode=='single' else [[center,1.3,80,0,0,r] for center in [-5.27,-2.6,0] for r in [.36,1.54]]
            q=min([least_squares(residual,p,bounds=(low,high)) for p in seeds],key=lambda q:q.cost)
            out.append(dict(group=group,model=mode,blue=7059.368+q.x[0],width=q.x[1],ratio=q.x[5] if mode=='O2' else '',sse=2*q.cost,bound=int(any(q.active_mask))))
    save('alternate.csv',out)
    z=vacuum(7059.368)/vacuum(5006.84)-1
    print(z,Planck18.luminosity_distance(z))
if __name__=='__main__':test()
