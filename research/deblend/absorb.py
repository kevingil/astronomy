from knots import *
def cross():
    d=np.load(cache/'knots-NE.npz')['d']
    a=np.array([d[:2].mean(axis=0),d[2:].mean(axis=0),d.mean(axis=0)])
    b=a.reshape(-1,len(wave))
    use=np.ones(len(wave),bool)
    for l,r in [(4800,4850),(5308,5351),(5520,5552),(5565,5590),(5760,6010),(6285,6315),(6850,6985),(7068,7190),(7580,7715),(8100,8380),(8390,9300)]:
        use&=(wave<l)|(wave>r)
    b[:,~use]=0
    w=gaussian_filter1d(use.astype(float),24)
    b-=gaussian_filter1d(b,24,axis=1)/np.maximum(w,.1)
    b[:,~use]=np.nan
    s=1.4826*np.nanmedian(abs(b),axis=0)
    s=np.maximum(s,.55*np.nanmedian(s))
    norm=1.4826*np.nanmedian(abs(b/s),axis=1)
    f=np.clip(np.nan_to_num((b/s)/norm[:,None]),-4,4)
    z=np.arange(500,4001)*.0002
    rows=[]
    for j in [0,1]:
        data,h=fits.getdata(cache/f'sdss-{j}.fits',header=True)
        lam=10**(h['COEFF0']+h['COEFF1']*np.arange(data.shape[1]))
        lam/=1.00028
        template=data[0]-gaussian_filter1d(data[0],33)
        template=np.clip(template,-.004,.004)
        scores=[]
        for group in np.array_split(z,20):
            rest=wave[None,:]/(1+group[:,None])
            model=np.interp(rest,lam,template)
            model[(rest<3550)|(rest>7000)]=0
            model=np.nan_to_num(model/s)
            model/=np.sqrt((model**2).sum(axis=1))[:,None]
            scores.append(f@model.T)
        values=np.hstack(scores).reshape(*a.shape[:-1],len(z))
        for m,stage in enumerate(['first','later','both']):
            for i,k in enumerate(ids):
                for l,label in enumerate(['.30','.43','local']):
                    y=values[m,i,l]
                    q=y.argmax()
                    cl=(abs(z-.43)<.004)
                    p=np.where(cl)[0][y[cl].argmax()]
                    rows.append(dict(id=k,stage=stage,width=label,template=23+j,z=round(z[q],5),score=y[q],relative=(y[q]-np.median(y))/mad(y,scale='normal'),cluster=round(z[p],5),cluster_score=y[p]))
    save('absorption.csv',rows)
if __name__=='__main__':cross()
