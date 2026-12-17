from companions import *
from fit import fit
def model(x,y,im,lim=1.25):
    use=(np.hypot(x,y)<lim)&np.isfinite(im)
    def fn(q):
        a,b,s,g,h,t,v=q
        return (g*np.exp(-.5*((x-a)**2+(y-b)**2)/s**2)+h+t*x+v*y-im)[use]
    seed=[0,0,.33,np.ptp(im[use]),np.median(im[use]),0,0]
    q=least_squares(fn,seed,bounds=([-.9,-.9,.145,0,-np.inf,-np.inf,-np.inf],[.9,.9,.9,np.inf,np.inf,np.inf,np.inf]))
    a,b,s,g=q.x[:4]
    return dict(dx=a,dy=b,offset=np.hypot(a,b),width=s*2.355,amp=g,bound=int(not q.success or any(q.active_mask)))
def reference(j):
    w,a,p=load(j,7050)
    t=read('../../deblend/NE-positions.csv')[0]
    u,v=p+[float(t[c])*5 for c in ('x','y')]
    i,h=int(round(v)),int(round(u))
    y,x=np.mgrid[-10:11,-10:11]
    d=a[(w>7066)&(w<7170)][:,i-10:i+11,h-10:h+11]
    return (x+h-u)*.2,(y+i-v)*.2,np.nanmedian(d,axis=0)
def main():
    g=np.load('compact.npz')
    with ThreadPoolExecutor(2) as pool:ctrl=list(pool.map(reference,range(4)))
    rows=[];sp=[]
    for j in range(4):
        for lim in [1.,1.25,1.6]:
            rows.append(dict(j=j,lim=lim,line='ref',**model(*ctrl[j],lim)))
            for k in pred:
                x,y,im=[g[f'{j}-{k}-{v}'] for v in ['x','y','im']]
                rows.append(dict(j=j,lim=lim,line=k,**model(x-.21,y-.04,im,lim)))
    for tag,I in [('first',[0,1]),('last',[2,3]),('both',list(range(4)))]:
        for k,lams in pred.items():
            w,d=[np.mean([g[f'{i}-{k}-{s}'].astype(float) for i in I],0) for s in ['w','spec']]
            if k!='O2':
                mu,s,flux,h=fit(w,d,lams[0])
                sp.append(dict(group=tag,k=k,center=mu,width=s,flux=flux,height=h,delta=mu-lams[0],bound=int(s<.701 or s>3.999 or abs(mu-lams[0])>2.99)))
            else:
                v=w-lams.mean()
                def residual(q):
                    a,b,u,s,A,B=q
                    return (a+b*v+A*np.exp(-.5*((w-lams[0]-u)/s)**2)+B*np.exp(-.5*((w-lams[1]-u)/s)**2)-d)[abs(v)<15]
                q=least_squares(residual,[0,0,0,1.4,30,30],bounds=([-np.inf,-np.inf,-3,.85,-np.inf,-np.inf],[np.inf,np.inf,3,3.5,np.inf,np.inf]))
                a,b,u,s,A,B=q.x
                sp.append(dict(group=tag,k=k,center=lams.mean()+u,width=s,flux=(A+B)*s*np.sqrt(2*np.pi),height='',delta=u,bound=int(any(q.active_mask))))
    save('profile.csv',rows);save('free.csv',sp)
    for k in ['ref',*pred]:
        print(k,[(round(t['width'],3),round(t['offset'],3),t['bound']) for t in rows if t['line']==k and t['lim']==1.25])
    for t in sp:
        if t['group']=='both':print(t['k'],round(t['center'],3),round(t['width'],3),round(t['delta'],3),round(t['flux'],1))
if __name__=='__main__':main()
