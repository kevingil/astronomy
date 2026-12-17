from frame import *
from scipy.ndimage import minimum_filter
lines={'O3':[5006.84],'weak':[4958.91],'Hb':[4861.33],'O2':[3726.032,3728.815],'double':[3726.032,3728.815],'Ne':[3868.76]}
which={'O3':['weak','Hb','O2'],'double':['Ne']}
speeds=np.arange(-200,201,100)
def vacuum(a):
    v=a
    for _ in range(3):
        s=(1.e4/v)**2
        v=a*(1+1.e-8*(8342.13+2406030/(130-s)+15997/(38.9-s)))
    return v
def predict(k,velocity=0):
    z=.71085 if k not in ('double','Ne') else 1.14643
    v=vacuum(np.array(lines[k]))*(1+z)*(1+velocity/299792.458)
    a=v
    for _ in range(3):a=a-(vacuum(a)-v)
    return a
Y,X=np.mgrid[-190:191,-190:191]
def sky(x,y):
    return ra-x*.2/(3600*np.cos(np.deg2rad(dec))),dec+y*.2/3600
def plane(job):
    j,k=job
    path=read('reg.csv')[j]
    for rep in range(3):
        try:
            w,f,c,m=get(j,predict(k).mean(),22)
            break
        except Exception as e:
            print(j,k,rep,str(e)[:80],flush=True)
            if rep==2:raise
            time.sleep(1.5)
    assert np.linalg.norm([float(m[a])-float(path[a]) for a in ('x','y')])<.1
    u,v=c.all_world2pix(*sky(X,Y),0)
    coords=np.stack([v+float(path['sy']),u+float(path['sx'])])
    m.update(k=k)
    G=np.isfinite(f).all(axis=0)
    G=distance_transform_edt(np.pad(G,1))[1:-1,1:-1]>=14
    good=map_coordinates(G.astype(float),coords,order=1)>.999
    def project(a):
        q=w-a.mean()
        sel=abs(q)<13.5
        g=np.exp(-.5*((w[:,None]-a)/1.35)**2).mean(1)
        basis=np.stack([g,q*0+1,q])*sel
        return np.linalg.pinv(basis.T)[0]
    B=np.stack([project(predict(k,v)) for v in speeds])
    z=(B@np.nan_to_num(f).reshape(len(w),-1)).reshape((len(B),*f.shape[1:]))
    A=[]
    for img in z:
        sm=gaussian_filter(img,1.7)-gaussian_filter(img,5.75)
        a=map_coordinates(sm,coords,order=1)
        a[~good]=np.nan
        A.append(a.astype('f'))
    print('projected',j,k,good.sum(),flush=True)
    return m,np.array(A)
def norm(z):
    d=np.isfinite(z)
    v=z[d]
    return (z-np.median(v))/mad(v,scale='normal')
def stack(data):
    mask=np.array([np.isfinite(j[0]) for j in data])
    n=mask.sum(0)
    q=np.nansum(data,axis=0)/np.maximum(1,n)
    q[:,n<(1 if len(data)==1 else 3)]=np.nan
    return np.stack([norm(z) for z in q])
def select(k,A):
    hits=[]
    for sign in (1,-1):
        B=sign*A
        P=np.nan_to_num(B,nan=-np.inf)
        ids=np.argwhere((P>=4.5)&(P==maximum_filter(P,size=(1,5,5))))
        chosen=[]
        for h,i,j in sorted(ids,key=lambda q:-P[tuple(q)]):
            if any((i-y)**2+(j-x)**2<=25 for y,x in chosen):continue
            chosen.append((i,j))
            a,b=sky(j-190,i-190)
            hits.append(dict(k=k,sign=sign,h=h,vel=speeds[h],i=i,j=j,ra=round(a,8),dec=round(b,8),score=round(float(P[h,i,j]),4)))
    return hits
def coordinates(r):return tuple(int(r[k]) for k in ('h','i','j'))
def test(rows,d):
    out=[]
    for r in rows:
        s=int(r['sign'])
        p=coordinates(r)
        vals={k:round(float(v[p])*s,4) for k,v in d.items()}
        out.append(dict(r,**vals))
    return out
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def run(initial):
    if initial:assert not Path('frozen.sha256').exists()
    else:
        for row in Path('frozen.sha256').read_text().splitlines():
            h,p=row.split('  ')
            assert h==sha(p)
    jobs=[(j,k) for k in lines for j in ([0] if initial else [1,2,3,4])]
    name='early' if initial else 'late'
    logs=[];data={}
    with ThreadPoolExecutor(3) as pool:
        for (j,k),(m,a) in zip(jobs,pool.map(plane,jobs)):
            logs.append(m);data.setdefault(k,[]).append(a)
    save(name+'-input.csv',logs)
    d={k:stack(v) for k,v in data.items()}
    if initial:
        rows=sum([select(k,d[k]) for k in which],[])
        for i,t in enumerate(rows):t['id']=i
        save('early.csv',test(rows,d))
        print('seeds',len(rows),flush=True)
        Path('frozen.sha256').write_text(''.join(sha(p)+'  '+p+'\n' for p in ['protocol.md','scan.py','frame.py','register.py','early.csv','reg.csv','early-input.csv','peaks.csv']))
        return
    a=read('early.csv')
    results=test(a,d)
    for t,r in zip(results,a):
        k=t['k']
        p=coordinates(r)
        t['later']=t[k]
        t['individual']=' '.join(str(round(float(norm(m[p[0]])[p[1:]])*int(r['sign']),2)) for m in data[k])
        t['support']=' '.join(q for q in which[k] if float(r[q])>=1.5 and float(t[q])>=2.5)
        t['passes']=int(float(t[k])>=4 and bool(t['support']))
        if float(t[k])>=4:print(t['id'],k,t['sign'],r['score'],t['later'],t['support'],flush=True)
    save('late.csv',results)
if __name__=='__main__':
    if sys.argv[1]=='both':run(True);run(False)
    else:run(sys.argv[1]=='early')
