"""Compare four compact light profiles using the local Euclid PSF stamps."""
from psf import *
from morph import fit_stamp,stars
from scipy.optimize import least_squares
def solve(ps,m,i,j,r,kind):
    n=45
    freq=np.fft.fftfreq(n)*2*np.pi
    u,v=np.meshgrid(freq,freq)
    F=np.fft.fft2(np.pad(ps,12))
    p=fit_stamp(m,i,j,r)[0]
    mu=fit_stamp(ps,10,10,r)[0]
    dx,dy=p[:2]-mu[:2]
    y,x=np.mgrid[-r:r+1,-r:r+1]
    mask=np.hypot(x,y)<=r
    x,y=x[mask],y[mask]
    B=np.array([x**0,x,y,x*x,x*y,y*y])
    a=m[i+y,j+x].astype(float)
    def fn(q,ret=False):
        t=np.exp(-1j*(u*q[0]+v*q[1]))
        if kind=='pair':
            rx,ry,f=q[2:]
            w=u*rx+v*ry
            t*=(1-f)*np.exp(-1j*f*w)+f*np.exp(1j*(1-f)*w)
        if kind in ('exp','gauss'):
            s,b,rho=q[2:]
            w=(s*u)**2+(b*v)**2+2*rho*s*b*u*v
            t*=np.exp(-.5*w) if kind=='gauss' else (1+w)**(-1.5)
        profile=np.fft.ifft2(t*F).real[22+y,22+x]
        A=np.vstack([profile,B])
        co=np.linalg.lstsq(A.T,a,rcond=None)[0]
        if ret:return co[0]
        return a-co@A
    init=[[]]
    lower,upper=[],[]
    if kind=='pair':
        init=[[.9,.1,.4],[.1,.9,.4],[.8,-.7,.4],[-.8,.7,.4],[-.6,-.7,.4]]
        lower,upper=[-2,-2,.05],[2,2,.5]
    if kind in ('gauss','exp'):
        init=[[.4,.4,0]]
        lower,upper=[.001,.001,-.98],[2,2,.98]
    best=min([least_squares(fn,[dx,dy,*start],bounds=([-2,-2,*lower],[2,2,*upper])) for start in init],key=lambda r:r.cost)
    major=minor=sep=''
    if kind in ('gauss','exp'):
        s,b,rho=best.x[2:]
        major,minor=np.sqrt(np.linalg.eigvalsh([[s*s,rho*s*b],[rho*s*b,b*b]])[::-1])*(.117741 if kind=='gauss' else .167835)
    if kind=='pair':sep=.1*np.hypot(*best.x[2:4])
    return dict(kind=kind,major_Re=major,minor_Re=minor,separation=sep,flux_nJy=fn(best.x,True)*10**((31.4-24.5)/2.5),sse=best.cost*2)
def run():
    m=fits.getdata(cache/'VIS.fits')
    ref=read('psfnear.csv')[:4]
    rows=[]
    for start in sorted(set(int(r['start']) for r in read('psf-test.csv'))):
        patch=get(start,21*5313*4)
        arr=np.frombuffer(patch,dtype='>f4').reshape(21,-1)
        for t in ref:
            row=next(r for r in read('psf-test.csv') if r['row']==t['row'])
            if int(row['start'])!=start:continue
            assert hashlib.sha256(patch).hexdigest()==row['sha']
            x=int(float(t['xcenter']))
            ps=arr[:,x-11:x+10]
            for j,i in [(406,470),*stars]:
                for r in [5,6,7]:
                    for kind in ['point','gauss','exp','pair']:
                        rows.append(dict(x=j,y=i,ref=t['row'],radius=r,**solve(ps,m,i,j,r,kind)))
            print(t['row'],flush=True)
    save('profiles.csv',rows)
if __name__=='__main__':run()
