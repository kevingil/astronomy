from examine import *
wave=4800+np.arange(3600)*1.25
def extract(j):
    q=read('results.csv')[0]
    off=2*np.array([int(q[c])-82 for c in ('k','i')])
    ids=[236,242,275,232,249,254]
    rows=read('neighbors.csv')
    p=np.array([[float(next(t for t in rows if t['id']==str(i))[c]) for c in ('west','north')] for i in ids])
    out=[]
    for b in bands:
        w,d,xy=load(j,b)
        yy,xx=np.indices(d.shape[1:])
        x,y=(xx-xy[0]-off[0])*.2,(yy-xy[1]-off[1])*.2
        keep=(np.hypot(x+.6,y+.5)<2.55)&np.isfinite(d[100])
        u,v=x[keep],y[keep]
        r2=(u-p[:,0,None])**2+(v-p[:,1,None])**2
        spectra=[]
        for sig in [.32,.42,.50]:
            width=np.array([sig*1.25,sig,sig,sig,sig,sig])
            A=np.array([*np.exp(-.5*r2/width[:,None]**2),u**0,u,v,u*u,v*v,u*v])
            spectra.extend(np.linalg.pinv(A.T)[:2]@d[:,keep].T)
        for r in r2[:2]:
            spectra.append(np.nanmean(d[:,keep][:,r<.32**2],axis=1)-np.nanmedian(d[:,keep][:,(r>1.)&(r<2.25)],axis=1))
        out.append(np.array([np.interp(np.arange(b,b+225,1.25),w,a) for a in spectra]))
    print('done',j,flush=True)
    return np.hstack(out)
def run(d):
    use=(wave>4840)&(wave<8410)
    for l,r in [(5565,5590),(5765,6010),(6283,6314),(6850,6985),(7060,7170),(7580,7715),(8090,8380)]:
        use&=(wave<l)|(wave>r)
    for lam in [3727.42,3868.76,4101.74,4340.47,4363.21,4861.33,4958.91,5006.84,5875.6,6300.3]:
        use&=abs(wave-lam*1.32046)>10
    use&=np.all(np.isfinite(d),axis=(0,1))
    d=np.nan_to_num(d)
    noise=mad((d-d.mean(0)).reshape(-1,len(wave)),axis=0,scale='normal')
    use&=noise<3*np.median(noise)
    s=np.maximum(gaussian_filter1d(noise,3),.65*np.median(noise))
    assert use.sum()>850
    h=gaussian_filter1d(use.astype(float),23)
    def high(f):return (f-gaussian_filter1d(f*use,23,axis=-1)/np.maximum(h,.1))*use
    y=np.vstack([d[:2].mean(0),d[2:].mean(0),d.mean(0)])
    y=high(y)/s
    y=np.clip(y/mad(y[:,use],axis=1,scale='normal')[:,None],-4,4)
    z=np.arange(500,4001)*.0002
    rows=[]
    for j in range(2):
        a,hdr=fits.getdata(cache/f'sdss-{j}.fits',header=True)
        v=10**(hdr['COEFF0']+hdr['COEFF1']*np.arange(a.shape[1]))/1.00028
        t=[]
        for zz in np.array_split(z,25):
            w=wave/(1+zz[:,None])
            b=high(np.interp(w,v,a[0]))
            b[(w<3550)|(w>7000)]=0
            b=np.clip(b,-.005,.003)/s
            t.append(y@(b/np.linalg.norm(b,axis=1)[:,None]).T)
        score=np.hstack(t)
        if j==1:
            c=(score-np.median(score,axis=1)[:,None])/mad(score,axis=1,scale="normal")[:,None]
            save("stellar-scan.csv",[dict(z=round(s,5),backEarly=c[2,n],frontEarly=c[3,n],backLate=c[10,n],frontLate=c[11,n]) for n,s in enumerate(z) if .29<=s<=.45])
        for n,f in enumerate(score):
            r=(f-np.median(f))/mad(f,scale='normal')
            k=r.argmax()
            g=np.argmax(np.where(abs(z-.32046)<.002,r,-np.inf))
            rows.append(dict(stage=['first','later','both'][n//8],id=[236,242][n%2],width=[.32,.42,.50,0][(n%8)//2],template=23+j,z=round(z[k],5),score=r[k],local=round(z[g],5),contrast=r[g]))
    save('absorption.csv',rows)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as pool:d=np.array(list(pool.map(extract,range(4))))
    np.savez_compressed(cache/'perimeter-abs.npz',d=d)
    run(d)
