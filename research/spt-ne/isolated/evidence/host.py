from loaddeep import *
from grid import cache

def fitband(k):
    raw=(cache/(k+'.fits')).read_bytes()
    f,h=fits.getdata(io.BytesIO(raw),header=True)
    u,v=WCS(h).celestial.all_world2pix(ra,dec,0)
    i,j=np.rint([u,v]).astype(int)
    y,x=np.mgrid[-10:11,-10:11]
    X,Y=(x+i-u)*.1,(y+j-v)*.1
    r=np.hypot(X,Y)
    def positions(half,pitch,lo):
        a,b=np.mgrid[-half:half+1,-half:half+1]
        keep=(np.hypot(a,b)<=half)&(np.hypot(a,b)>lo)
        return np.c_[b[keep],a[keep]]*pitch
    ctr=np.vstack([[0,0],positions(24,5,2)])
    free=positions(4,1,-1)
    c=np.vstack([ctr,free])
    stamps=f[y+j+c[:,1,None,None],x+i+c[:,0,None,None]].astype(float)
    light=np.median(stamps[:len(ctr),(r>.5)&(r<.9)],axis=1)
    select=(light[1:]>light[0]*.5)&(light[1:]<light[0]*2)
    out=[]
    for lim in [.65,.9]:
        for scale in [.08,.13,.20]:
            use=r<lim
            G=np.exp(-.5*(r/scale)**2)
            M=np.array([G,X**0,X,Y,X*X,X*Y,Y*Y])[:,use]
            weights=np.linalg.solve(M@M.T,M)[0]*2*np.pi*(scale/.1)**2
            amps=stamps[:,use]@weights
            m=amps[1:len(ctr)][select]
            shift=free[amps[len(ctr):].argmax()]*.1
            S=mad(m,scale='normal')
            score=(amps[0]-np.median(m))/S
            out.append(dict(k=k,limit=lim,sigma=scale,amplitude=amps[0],nJy=amps[0]*10**((31.4-h['MAGZERO'])/2.5),n=len(m),median=np.median(m),scatter=S,score=score,higher=sum(m>=amps[0]),west=shift[0],north=shift[1],pass_test=int(np.linalg.norm(shift)<=.2 and score>=3),sha=hashlib.sha256(raw).hexdigest()))
    return out
if __name__=='__main__':
    save('host.csv',fitband('VIS')+fitband('Q1'))
