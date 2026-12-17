from colors import *
from control import keys
def omit():
    d=np.load('controls.npz')
    rows=[]
    blocks=[[0],[1],[2,3],[4]]
    for k in keys:
        v=np.array([np.mean([d[k+str(j)] for j in block],axis=0) for block in blocks])
        for i in [-1,0,1,2,3]:
            f=np.mean(v[np.arange(4)!=i],axis=0)
            sky=f[225:];sky=sky[np.isfinite(sky)]
            s=mad(sky,scale='normal')
            rows.append(dict(k=k,omit=i,contrast=round(float((f[112]-np.median(sky))/s),2),above=int(sum(sky>=f[112])),n=len(sky)))
    return rows
def centroids():
    d=np.load('small.npz');rows=[]
    for t in read('colors.csv'):
        if not t['band'].startswith(('NIR','VIS')) or float(t['extended'])==0:continue
        k=t['band'];dx,dy=d[k+'-offt']
        Y,X=np.mgrid[-26:27,-26:27].astype(float)
        x,y=(X-dx)*.1-float(t['dx']),(Y-dy)*.1-float(t['dy'])
        s=np.hypot(float(t['psf'])/2.355,.12)
        for lim in [.8,1.,1.2]:
            q=np.hypot(x,y)<lim
            a,b,z=x[q],y[q],d[k+'-t'][q].astype(float)
            z=(z-np.median(z))/np.ptp(z)
            P=np.stack([a*0+1,a,b,a*a,a*b,b*b])[:3 if t['degree']=='1' else 6].T
            def fn(p):
                c,e,h=p
                v=z-h*np.exp(-.5*((a-c)**2+(b-e)**2)/s**2)
                return v-P@np.linalg.lstsq(P,v,rcond=None)[0]
            sol=least_squares(fn,[0,0,1],bounds=([-.45,-.45,0],[.45,.45,5]))
            c,e,h=sol.x
            rows.append(dict(k=k,lim=lim,degree=t['degree'],west=c,north=e,offset=np.hypot(c,e),bound=int(any(sol.active_mask))))
    return rows
if __name__=='__main__':
    o=omit();c=centroids()
    save('omit.csv',o);save('centers.csv',c)
    for key in keys:print(key,[t['contrast'] for t in o if t['k']==key])
    for k in ['VIS','NIR_Y','NIR_J','NIR_H']:
        print(k,np.round([[t['west'],t['north']] for t in c if t['k']==k],2).T)
