"""Check continuum redshift repeatability in new local fits using two galaxy templates."""
from continuum import *
def run():
    d=np.load(cache/'local89.npz')['d']
    use=np.ones(len(wave),bool)
    for l,r in [(4800,4840),(5300,5350),(5517,5550),(5566,5588),(5758,6015),(6280,6318),(6850,6985),(7060,7190),(7580,7720),(8100,8380),(8410,9300)]:
        use&=(wave<l)|(wave>r)
    # Suppress narrow OH residuals and discontinuities near the MUSE slice boundaries.
    scatter=mad((d-d.mean(axis=0)).reshape(-1,len(wave)),axis=0,scale='normal')
    use&=scatter<3*np.median(scatter)
    use&=abs((wave-4800+112.5)%225-112.5)>3
    w=gaussian_filter1d(use.astype(float),20)
    def high(f):
        return (f-gaussian_filter1d(f*use,20,axis=-1)/np.maximum(w,.1))*use
    f=high(d)
    s=np.maximum(gaussian_filter1d(scatter,3),np.median(scatter)*.6)
    f=np.stack([f[:2].mean(axis=0),f[2:].mean(axis=0),f.mean(axis=0)])
    f=f.reshape(-1,len(wave))/s
    f=np.clip(f/mad(f[:,use],axis=1,scale='normal')[:,None],-3.5,3.5)
    z=np.arange(500,4001)*.0002
    rows=[]
    for j in [0,1]:
        a,h=fits.getdata(cache/f'sdss-{j}.fits',header=True)
        l=10**(h['COEFF0']+h['COEFF1']*np.arange(a.shape[1]))/1.00028
        t=a[0].astype(float)
        scores=[]
        for group in np.array_split(z,40):
            lam=wave/(1+group[:,None])
            basis=high(np.interp(lam,l,t))
            basis[(lam<3550)|(lam>7000)]=0
            basis=np.clip(basis,-.005,.003)/s
            basis/=np.linalg.norm(basis,axis=1)[:,None]
            scores.append(f@basis.T)
        tests=np.hstack(scores).reshape(3,3,4,-1)
        for idx,i in enumerate(peaks[:4]):
            for m in range(3):
                for stage,y in zip(['first','later','both'],tests[:,m,idx]):
                    v=(y-np.median(y))/mad(y,scale='normal')
                    row=dict(id=i,mode=m,stage=stage,template=j+23)
                    for key,lo,hi in [('all',.1,.8),('near',.42,.44),('gal',.425,.4262),('gas',.429,.4308)]:
                        q=np.argmax(np.where((z>=lo)&(z<=hi),v,-np.inf))
                        row[key]=round(z[q],5)
                        row[key+'_contrast']=round(v[q],2)
                    rows.append(row)
    save('stellar.csv',rows)
if __name__=='__main__':run()
