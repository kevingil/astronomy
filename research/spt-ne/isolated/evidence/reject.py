from archive import *
def fit(data='strips'):
    a=np.load(('strips' if data=='strips' else 'again')+'.npz')
    out=[]
    for t in read(data+'.csv'):
        if t['b']!='0':continue
        j=t['j']
        d=a[j+'0'].astype(float)
        flags=a[j+'2'].astype(int)
        y,x=np.mgrid[-32:33,-32:33]
        X=(x-float(t['x']))*.1
        Y=(y-float(t['y']))*.1
        R=np.hypot(X,Y)
        nz=(flags&0xffffff)!=0
        for s in [.08,.13]:
            G=np.exp(-.5*(R/s)**2)
            for lim in [.65,.9]:
                mask=(R<lim)&(~nz)
                M=np.array([G,X**0,X,Y,X*X,X*Y,Y*Y])[:,mask]
                w=np.linalg.solve(M@M.T,M)[0]*2*np.pi*(s/.1)**2
                f=10**((31.4-float(t['zp']))/2.5)/float(t['exptime'])
                score=w@d[mask]*f
                sig=np.linalg.norm(w*a[j+'1'][mask])*f if data=='strips' else ''
                out.append(dict(source=data,j=j,sigma=s,limit=lim,masked=np.sum(nz&(R<.25)),flag=flags[32,32],center=d[32,32],med=np.median(d[(R<.65)&(R>.3)]),nJy=score,stat=sig))
    return out
if __name__=='__main__':save('pixels.csv',fit()+fit('rerun'))
