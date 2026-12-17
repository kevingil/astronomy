from positions import *
from scipy.sparse import csr_matrix
def centers(key):
    return read(key+'-positions.csv')
def matrix(t,xy,shape):
    p=np.array([[float(r[k]) for k in ['x','y']] for r in t])
    output=[]
    yy,xx=np.mgrid[-10:11,-10:11]
    weights=[]
    for i in range(len(t)):
        if t[i]['usable']=='0':continue
        u,v=p[i]/.2+xy
        x,y=xx+int(round(u)),yy+int(round(v))
        a,b=(x-u)*.2,(y-v)*.2
        m=(a*a+b*b<1.8**2)&(x>=0)&(x<shape[1])&(y>=0)&(y<shape[0])
        a,b=a[m],b[m]
        sep=np.hypot(*(p-p[i]).T)
        def profile(x,y):return np.exp(-.5*(x*x+y*y)/.36**2)
        arr=[profile(a,b),a**0,a,b]+[profile(a-h,b-k) for h,k in p[(sep>0)&(sep<2.4)]-p[i]]
        A=np.array(arr)
        ridge=np.eye(len(arr))*.04
        ridge[:4,:4]=0
        weight=np.linalg.solve(A@A.T+ridge,A)[0]
        output.append((y[m]*shape[1]+x[m],weight))
        weights.append(float(np.sum(weight**2)**.5))
    W=csr_matrix((np.concatenate([q for _,q in output]),np.concatenate([idx for idx,_ in output]),np.cumsum([0]+[len(idx) for idx,_ in output])),shape=(len(output),np.prod(shape)),dtype='f')
    return W,np.array(weights)
def extract(job):
    key,j=job
    a,b,dir,_,off=field(key)
    t=centers(key)
    vals=[]
    metadata=[]
    for k in bands:
        path=dir/f'{j}-{k}.npz'
        f=np.load(path)
        d=f['flux']
        hdr=read(path.with_suffix('.csv'))[0]
        assert hashlib.sha256(d.tobytes()).hexdigest()==hdr['science']
        w=WCS(fits.Header.fromstring(f['h'].item()))
        xy=np.array(w.all_world2pix(a,b,0))-[float(off[j][c]) for c in ['dx','dy']]
        if k==4800:
            W,err=matrix(t,xy,d.shape[1:])
            ref=(xy,d.shape[1:])
        assert np.max(abs(ref[0]-xy))<.01 and d.shape[1:]==ref[1]
        g=d.reshape(len(d),-1).T
        y=W@g.astype('f',copy=False)
        wave=f['wave']
        sample=np.arange(k,k+225,1.25)
        ix=np.searchsorted(wave,sample)
        q=(sample-wave[ix-1])/(wave[ix]-wave[ix-1])
        h=(y[:,ix-1]*(1-q)+y[:,ix]*q).astype('f')
        vals.append(h)
        metadata.append(dict(field=key,j=j,block=hdr['block'],start=k,raw=hdr['raw'],science=hdr['science'],extracted=hashlib.sha256(h.tobytes()).hexdigest()))
    s=np.hstack(vals)
    print(key,j,s.shape,np.isfinite(s).mean(),flush=True)
    return s,metadata
def process(key,ids,label):
    with ThreadPoolExecutor(2) as pool:out=list(pool.map(extract,[(key,i) for i in ids]))
    save(key+'-'+label+'.csv',[r for _,m in out for r in m])
    return [x for x,_ in out]
if __name__=='__main__':
    for key in fields:
        a=process(key,[0,1],'early')
        # Temporary discovery spectra only, verified on load.
        for j,v in enumerate(a):np.save(cache/f'joint-{key}-{j}.npy',v)
