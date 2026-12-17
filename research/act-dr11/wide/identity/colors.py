from maps import *
from scipy.optimize import least_squares
def run():
    d=np.load('small.npz')
    out=[];refs=[]
    for t in read('bands.csv'):
        k=t['filter_name']
        def load(tag):
            v=d[k+'-'+tag]
            i=len(v)//2
            Y,X=np.mgrid[-i:i+1,-i:i+1].astype(float)
            a,b=d[k+'-off'+tag]
            return (X-a)*.1,(Y-b)*.1,v
        stars=[]
        for tag in ['20','22','43']:
            X,Y,V=load(tag)
            q=np.hypot(X,Y)<1.15
            x,y,z=X[q],Y[q],V[q].astype(float)
            z=(z-np.median(z))/np.ptp(z)
            def fun(p):
                a,b,s,h,c,u,v=p
                return h*np.exp(-.5*((x-a)**2+(y-b)**2)/s**2)+c+u*x+v*y-z
            sol=least_squares(fun,[0,0,.28,1,0,0,0],bounds=([-.35,-.35,.05,0,-3,-2,-2],[.35,.35,.8,3,3,2,2]))
            a,b,s=sol.x[:3]
            ref=next(r for r in read('../refs.csv') if r['peak_id']==tag)
            stars.append([a-float(ref['west']),b-float(ref['north']),s])
            refs.append(dict(band=k,id=tag,dx=stars[-1][0],dy=stars[-1][1],fwhm=2.355*s,scatter=np.std(sol.fun),bound=int(any(sol.active_mask))))
        dx,dy,s=np.median(stars,axis=0)
        X,Y,V=load('t')
        for ext in [0,.12]:
            w=np.hypot(s,ext)
            for degree in [1,2]:
                def fit(x0,y0):
                    x,y=X-x0-dx,Y-y0-dy
                    r=np.hypot(x,y)
                    g=np.exp(-.5*(r/w)**2)/(2*np.pi*(w/.1)**2)
                    mask=r<min(1.2,max(.75,w*3.1))
                    basis=[g,x*0+1,x,y]
                    if degree==2:basis.extend([x*x,x*y,y*y])
                    return (np.linalg.pinv(np.array(basis)[:,mask].T)@V[mask])[0]
                f=fit(0,0)
                sky=[fit(i*.35,j*.35) for i in range(-4,5) for j in range(-4,5) if 9<=i*i+j*j<=16 and np.hypot(i*.35-1.94,j*.35+.51)>1.2]
                v=mad(sky,scale='normal')
                out.append(dict(band=k,extended=ext,degree=degree,dx=round(dx,3),dy=round(dy,3),psf=round(2.355*s,3),flux=round(f,5),scatter=round(v,5),contrast=round((f-np.median(sky))/v,2),above=int(sum(sky>=f)),n=len(sky)))
    return refs,out
if __name__=='__main__':
    refs,out=run()
    save('psf.csv',refs);save('colors.csv',out)
    for k in dict.fromkeys(t['band'] for t in out):
        print(k,[t['contrast'] for t in out if t['band']==k],[round(t['fwhm'],2) for t in refs if t['band']==k])
