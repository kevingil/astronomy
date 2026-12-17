from fit import *
def groups(i):
    table=read('retry.csv')
    d=np.load('optical.npz')
    deep=next(t for t in table if t['oid']=='132696')
    visits=[t for t in table if t!=deep]
    for tag,q in [('A',visits[::2]),('B',visits[1::2]),('deep',[deep])]:
        x,y=np.array([[float(t[k+str(i)]) for t in q] for k in ['x','y']])
        assert np.ptp(x)<1.e-4 and np.ptp(y)<1.e-4
        m=np.mean([d[t['oid']+'-'+str(i)] for t in q],axis=0)
        Y,X=np.mgrid[-25:26,-25:26]
        yield tag,(X-x[0])*.1,(Y-y[0])*.1,m
def model(X,Y,Z,lim,degree):
    keep=np.hypot(X,Y)<lim
    x,y,z=X[keep],Y[keep],Z[keep]*1e3
    P=np.stack([x*0+1,x,y,x*x,x*y,y*y][:3 if degree==1 else 6],axis=1)
    B=np.linalg.pinv(P)
    def predict(p):
        u,v,s,t,g=p
        r=(x-u)/s
        q=(y-v-g*(x-u))/t
        return np.exp(-.5*(r*r+q*q))
    def outputs(p):
        G=predict(p)
        gp=G-P@(B@G)
        amp=max(0,z@gp/(gp@gp))
        return amp,P@(B@(z-amp*G))+amp*G-z
    def fn(p):return outputs(p)[1]
    bounds=([-.45,-.45,.055,.055,-1.9],[.45,.45,.38,.38,1.9])
    q=min([least_squares(fn,seed,bounds=bounds) for seed in [[0,0,.14,.12,0],[.1,-.04,.2,.1,-.5],[-.12,.1,.12,.1,.35]]],key=lambda v:v.cost)
    a,b,s,t,g=q.x
    amp,e=outputs(q.x)
    U,D,V=np.linalg.svd([[s,0],[g*s,t]])
    return dict(west=a,north=b,dist=np.hypot(a,b),major=2.355*D[0],minor=2.355*D[1],angle=np.degrees(np.arctan2(*U[::-1,0]))%180,peak=amp/1000,scatter=mad(e,scale='normal')/1000,bound=int(any(q.active_mask) or not q.success or amp==0))
def measure():
    rows=[]
    for i in (0,4,17):
        for tag,x,y,img in groups(i):
            z=gaussian_filter(img,1.)
            hit=(maximum_filter(z,5)==z)
            sep=np.min(np.hypot(x[hit],y[hit]))
            for lim in (.55,.75,1.):
                for deg in (1,2):rows.append(dict(id=i,group=tag,lim=lim,deg=deg,nearest=sep,**model(x,y,img,lim,deg)))
    return rows
if __name__=='__main__':
    a=measure()
    save('light.csv',a)
    for i in (0,4,17):
        for g in ('A','B','deep'):
            rows=[t for t in a if t['id']==i and t['group']==g]
            good=[t for t in rows if not t['bound']]
            print(i,g,round(rows[0]['nearest'],3),len(good),*[round(float(np.median([t[k] for t in good])),3) for k in ('west','north','major','minor') if good])
