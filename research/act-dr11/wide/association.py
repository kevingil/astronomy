from light import *
from nearest import coor
def ratios():
    d=np.load('foreground.npz')
    rows=[]
    for tag,J in [('early',[0]),('late',[1,2,3,4]),('all',range(5))]:
        k=['O3','weak','Hb','O2']
        A,B=[np.stack([np.mean([d[f'{i}-{j}-{q}flux'] for j in J],axis=0) for q in k]) for i in (0,4)]
        mult=B[0,0]/A[0,0]
        pred=A[:,0]*mult
        P=B[:,1:]
        median=np.nanmedian(P,axis=1)
        sig=mad(P,axis=1,nan_policy='omit',scale='normal')
        w=pred[1:]/sig[1:]**2
        ok=np.isfinite(P[1:]).all(0)
        z=w@(B[1:]-median[1:,None])
        for h,q in enumerate(k):
            rows.append(dict(tag=tag,k=q,scale=mult,pred=pred[h],actual=B[h,0],scatter=sig[h],delta=(B[h,0]-pred[h])/sig[h],n=ok.sum(),higher=(z[1:][ok]>=z[0]).sum(),score=(z[0]-np.median(z[1:][ok]))/mad(z[1:][ok],scale='normal')))
    return rows
def lens():
    p=coor(read('early.csv'))
    a,b=p[0],p[4]
    vec=b-a
    out=[]
    for key,t in [('VIS2',read('peaks.csv')[1]),('VIS3',read('peaks.csv')[2]),('6dF',dict(ra=63.5499167,dec=-46.2083056))]:
        o=coor([t])[0]
        s=(o-a)@vec/(vec@vec)
        angle=np.arccos((a-o)@(b-o)/(np.linalg.norm(a-o)*np.linalg.norm(b-o)))
        out.append(dict(center=key,sep=np.linalg.norm(vec),fraction=s,perp=np.linalg.norm(o-a-s*vec),angle=np.degrees(angle)))
    return out
def double():
    d=np.load('stamps.npz')
    rows=[]
    for tag,J in [('early',[0]),('late',[1,2,3,4]),('all',range(5))]:
        w,A,z,p=sumdata(d,17,'double',J)
        q=w-p.mean()
        ok=abs(q)<13.5
        for kind,y in zip(['plane','raw'],A):
            def fn(r):
                u,v,s,h,g,b,m=r
                return (h*np.exp(-.5*((q-u)/s)**2)+g*np.exp(-.5*((q-v)/s)**2)+b+q*m-y)[ok]
            obj=least_squares(fn,[-3,3,1.2,130,210,0,0],bounds=([-5,1,.8,0,0,-np.inf,-np.inf],[-1,5,3.5,np.inf,np.inf,np.inf,np.inf]))
            u,v,s,h,g=obj.x[:5]
            C=np.linalg.pinv(obj.jac.T@obj.jac)*(obj.fun@obj.fun)/(len(obj.fun)-7)
            delta=np.array([-1,1,0,0,0,0,0])
            rows.append(dict(tag=tag,kind=kind,blue=u+p.mean(),red=v+p.mean(),split=v-u,expected=np.ptp(p),formal=np.sqrt(delta@C@delta),width=s,ratio=g/h,bound=int(any(obj.active_mask))))
    return rows
def references():
    f,h=fits.getdata(cache/'ACT-VIS.fits',header=True)
    w=WCS(h).celestial
    rows=[]
    for t in read('peaks.csv'):
        i,j=w.all_world2pix(float(t['ra']),float(t['dec']),0)
        x,y=np.rint([i,j]).astype(int)
        if min(x,y,459-x,459-y)<12 or float(t['snr'])<40:continue
        Y,X=np.mgrid[-10:11,-10:11]
        q=model((X+x-i)*.1,(Y+y-j)*.1,f[Y+y,X+x],.55,1)
        if not q['bound'] and q['dist']<.15 and q['peak']>10*q['scatter']:
            rows.append(dict(peak_id=t['i'],**q))
    return rows
if __name__=='__main__':
    for name,fun in [('ratios',ratios),('lens',lens),('split',double),('refs',references)]:
        save(name+'.csv',fun())
