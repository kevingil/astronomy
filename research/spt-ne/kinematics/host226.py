from visits import *
from scipy.signal import correlate
pos=next(q for q in read('shape.csv') if q['k']=='O3' and q['group']=='all' and q['lim']=='1.2' and q['ell']=='0')
u,v=[float(pos[k]) for k in ('west','north')]
def score():
    a=np.load('visits.npz')
    jobs=read('visits.csv')
    meta=[q for q in jobs if q['oid'] not in ('VIS','Q1')]
    assert all(np.allclose([float(t[k]) for k in ('dx','dy')],[float(meta[0][k]) for k in ('dx','dy')]) for t in meta)
    images={t['oid']:a[t['oid']]*10**((31.4-float(t['zp']))/2.5) for t in jobs}
    for name,g in [('A',meta[::2]),('B',meta[1::2]),('visits',meta)]:
        images[name]=np.mean([images[t['oid']] for t in g],axis=0)
    y,x=np.mgrid[-10:11,-10:11]
    b,c=np.mgrid[-30:31,-30:31]*.1
    R=np.hypot(b,c)
    rows=[]
    for name,f in images.items():
        row=next((t for t in jobs if t['oid']==name),meta[0])
        X=(x-float(row['dx']))*.1-u
        Y=(y-float(row['dy']))*.1-v
        for sig in [.08,.13,.2]:
            for radius in [.65,.9]:
                keep=np.hypot(X,Y)<radius
                M=np.stack([np.exp(-.5*(X*X+Y*Y)/sig**2),X**0,X,Y,X**2,X*Y,Y**2])[:,keep]
                weights=X*0
                weights[keep]=np.linalg.pinv(M.T)[0]*2*np.pi*(sig/.1)**2
                amps=correlate(f.astype(float),weights,mode='valid')
                bg=amps[(R>1)&(R<2.8)]
                peak=np.unravel_index(np.where(R<.61,amps,-np.inf).argmax(),amps.shape)
                noise=mad(bg,scale='normal')
                rows.append(dict(id=name,sig=sig,radius=radius,nJy=amps[30,30],median=np.median(bg),noise=noise,score=(amps[30,30]-np.median(bg))/noise,west=c[peak]+u,north=b[peak]+v,peak=amps[peak]))
    return rows
if __name__=='__main__':save('optical.csv',score())
