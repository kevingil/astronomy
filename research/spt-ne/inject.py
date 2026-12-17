"""Small blind recovery experiment on copies of the discovery data only."""
from search import scan,tabulate,lines,base,save,np,x
from grid import load,filter_cube

def test():
    rng=np.random.default_rng(4468235)
    objects=[]
    for i in range(20,121,20):
        for j in range(20,121,20):
            objects.append(dict(i=i,j=j,z=rng.uniform(.291,.303),
                                sigma=rng.choice([1.9,2.7]),peak=rng.choice([4.,10.,25.])))
    d=np.zeros((3600,*x.shape),'f')
    for b in [4800,6150,6375]:
        both=[]
        for block in (0,1):
            v,a,xy=load(block,b)
            for t in objects:
                u,w=xy+2*np.array([t['j']-70,t['i']-70])+rng.uniform(-.3,.3,2)
                sy,sx=np.s_[int(w)-10:int(w)+11,int(u)-10:int(u)+11]
                yy,xx=np.mgrid[sy,sx]
                spatial=np.exp(-((xx-u)**2+(yy-w)**2)/(2*t['sigma']**2))
                for lam,ratio in zip(lines[:4],[.8,.48,1/2.98,1.]):
                    mu=lam*(1+t['z'])
                    if b<=mu<b+225:
                        a[:,sy,sx]+=t['peak']*ratio*np.exp(-.5*((v-mu)/1.45)**2)[:,None,None]*spatial
            both.append(filter_cube(a,xy)[20:200])
        pair=sum(both)/np.sqrt(2.)
        s=np.nanmedian(abs(pair[:,::2,::2]),axis=(1,2))*1.4826
        start=int((b-4800)/1.25)
        d[start:start+180]=np.nan_to_num(pair/np.maximum(1,s[:,None,None]))
    rows=tabulate(scan(d))
    for t in objects:
        t['found']=int(any(r['sign']==1 and abs(r['z']-t['z'])<.0006 and
                            np.hypot(r['i']-t['i'],r['j']-t['j'])<=2 for r in rows))
    save(base/'injections.csv',objects)
    for p in [4.,10.,25.]:
        sub=[t for t in objects if t['peak']==p]
        print(p,sum(t['found'] for t in sub),len(sub))

if __name__=='__main__':
    test()
